//! The unified `0xF8` step proof of Llama Nano 8M and its standalone verifier.
//! Author: Deepak Buddha.
//!
//! A `TVF8STP2` archive (1 file per step) holds the 329-byte
//! `F8StepStatement`, the Nano model expectation, the `0xB8` forward + masked
//! backward proof, its 2 B.3 sections (`.b3h` head, `.b3l` layers), the
//! `TVOPT19v4` optimizer proof and the opening of the step's batch digest
//! against the registered dataset root `H_D` (empty when the run registers
//! none), sealed by a domain-separated BLAKE3 digest over every byte before
//! it.
//!
//! [`verify_f8_step`] decodes 1 archive strictly, pins the statement in this
//! build's mode (a record build refuses the DEV bytes `0xF4` and `0xF5`),
//! opens the batch digest against a pinned `H_D`, verifies the `0xB8` proof
//! with both B.3 sections (the `zkml_verify_file --b3-full` pipeline),
//! verifies the optimizer proof through the caller's [`Opt19Verify`] at the
//! statement's step index, then binds the statement to both proofs: forward
//! and backward statement digests, batch, `OR14_in`, `OR14_out`, `MR14_in`,
//! statement byte, recipe words, the AdamW step and its 8 hyper words
//! (recomputed here by `adam_hyper`), the clip words, the optimizer's 57
//! PubST scales against `build_pub_st` of the verified forward's leaf fracs,
//! the design pair (`0xF8` with `0xB8`, `0xF9` with `0xB9`), and the `0xB8`
//! MR14 and BR14 records against the roots the optimizer's `O_end` opened.
//! The `0xB8` pipeline adopts process-global state, so 1 process verifies at
//! most 1 step. [`verify_f8_m2_chain`] runs the 6 handoff obligations and the
//! committed start pin on the exact statement bytes, the `H_D` openings at
//! distinct slots, then each step through a caller-supplied runner (a child
//! process) that must echo the seal and the statement digest of the bytes it
//! verified. [`verify_f8_epoch`] does the same for `N` steps: every link,
//! then distinct batches, OR14 states and statements over the whole chain,
//! then each kept archive.
//!
//! The separately versioned development `TVF8STP3` adds canonical B3 wgrad
//! messages. Its composed verifier requires all 342 closing claims against
//! the same main-proof commitments. Producer floor and embedding scatter
//! bindings remain open; this format does not enable record admission.
//! `TVF8STP4` also requires both producer bridges and the optimizer's
//! matching BR14 FLOOR opening. It remains a development format.
//! `TVF8STP8` requires the extended backward checks, layer input-gradient
//! GEMMs, and the forward operand openings used for those checks.
//! `TVF8STP9` also binds the exact-field B.2 SiLU derivative at every layer.
//! TVF8STPC adds the final loss-masked row and derives the five B.3 operand
//! grids from the verified forward ledger. Older formats are replay only.
//!
//! Zero prover: this module links verifier code only.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use zkml_verifier::expectation::{ModelExpectation, PinMode};
use zkml_verifier::fasr_next::{
    base_version, dev_statement_refusal_line, is_declared_weight_fracs_design, is_m1_chain_design, is_m1_step_design, is_part_f, STMT_DEV,
};
use zkml_verifier::profile::Profile;
use zkml_verifier::sound_inference::{LeafFracs, SoundInferenceStatement, MIN_PCS_QUERIES};
use zkml_verifier::statement_v14::{MODE_7, STMT_V14};

use super::b3_gemm_ver::NANO_BR14_WGRAD_CLAIMS;
use super::b3_dgrad::{DGRADS_PER_LAYER, NANO_DGRAD_MODEL_CLAIMS};
use super::b3_gradient_bridge::{FLOOR_BLOCKS, GradientBridgePayload, MAX_BRIDGE_BYTES};
use super::b3_wgrad_wire::{self, B3WgradPayload};
use super::dataset_merkle::{self as dm, DatasetOpening};
use super::f8_contract::{self as f8, F8Mode, F8Refusal, F8StepStatement, PubSt, F8_STMT_LEN};
use super::fp32_rne_ref;
use super::m1_bwd_chain::{head_b3, layers_b3};
use super::m1_bwd_section::{M1BwdChainPayload, CHAIN_MAGIC};
use crate::fasr_next::c2p_verify::verify::{query_count, FIELD_GF3, MODE_H1K3E, SETTLED};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use crate::resident::model::sound::{
    validate_declared_weight_fracs_57, LayerLeafFracs, LayerSource, WeightFracs, DECLARED_SCALE_MAX, DECLARED_SCALE_MIN,
};
use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
use crate::skel::v4v::bwd::DsScales;
use crate::skel::v4v::bwd_head::{ce_scale, LossMask};
use crate::verifier_boundary::verify_sound_inference_streamed_sv;

// ---- Refusals

pub const CLASS_STEP: &str = "F8Step";
pub const NAME_ARCHIVE: &str = "ArchiveCodec";
pub const NAME_SEAL: &str = "ArchiveSeal";
pub const NAME_STMT: &str = "StepStatement";
pub const NAME_EXPECT: &str = "ModelExpectation";
pub const NAME_MAIN: &str = "Main0xB8";
pub const NAME_HEAD: &str = "HeadB3";
pub const NAME_LAYERS: &str = "LayersB3";
pub const NAME_WGRADS: &str = "B3WeightGradients";
pub const NAME_GRADIENT_BRIDGE: &str = "B3GradientBridge";
pub const NAME_OPT19: &str = "Optimizer";
pub const NAME_ONE_STEP: &str = "OneStepPerProcess";
pub const NAME_FWD: &str = "FwdDigest";
pub const NAME_BWD: &str = "BwdDigest";
pub const NAME_BATCH: &str = "BatchDigest";
pub const NAME_OR14_IN: &str = "Or14In";
pub const NAME_OR14_OUT: &str = "Or14Out";
pub const NAME_MR14_IN: &str = "Mr14In";
pub const NAME_MR14_TIE: &str = "Mr14Tie0xB8";
pub const NAME_BR14_TIE: &str = "Br14Tie0xB8";
pub const NAME_DESIGN_PAIR: &str = "DesignPair";
pub const NAME_PUB_ST: &str = "PubStForward";
pub const NAME_DECLARED_FRACS: &str = "DeclaredFracs57";
pub const NAME_STMT_TIE: &str = "StmtByteTie";
pub const NAME_RECIPE: &str = "RecipeWords";
pub const NAME_STEP_T: &str = "AdamStep";
pub const NAME_HYPER: &str = "AdamHyperWords";
pub const NAME_CLIP: &str = "ClipWords";
pub const NAME_DATASET: &str = "DatasetRoot";
pub const NAME_DATASET_SLOT: &str = "DatasetSlot";
pub const NAME_BATCH_PIN: &str = "BatchPin";
pub const NAME_OR14_PIN: &str = "Or14InPin";
pub const NAME_RUNNER: &str = "StepRunner";
pub const NAME_ECHO: &str = "StepEcho";

/// A named refusal of the step or chain verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8StepRefusal {
    pub class: &'static str,
    pub name: &'static str,
    pub why: String,
}

impl F8StepRefusal {
    pub fn line(&self) -> String {
        format!("REFUSED {} {} ({})", self.class, self.name, self.why)
    }
}

impl From<F8Refusal> for F8StepRefusal {
    fn from(r: F8Refusal) -> Self {
        F8StepRefusal { class: r.class.name(), name: r.name, why: r.why }
    }
}

pub type StepRes<T> = Result<T, F8StepRefusal>;

fn rf(name: &'static str, why: impl Into<String>) -> F8StepRefusal {
    F8StepRefusal { class: CLASS_STEP, name, why: why.into() }
}

fn need(ok: bool, name: &'static str, why: impl FnOnce() -> String) -> StepRes<()> {
    if ok { Ok(()) } else { Err(rf(name, why())) }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Exactly 64 ASCII hex digits.
pub fn hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

// ---- The archive

pub const ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP2";
pub const ARCHIVE_VERSION: u32 = 2;
pub const MAX_PART: u64 = 1 << 28;
pub const N_PARTS: usize = 6;
pub const PART_NAMES: [&str; N_PARTS] = ["expect", "main_0xb8", "head_b3", "layers_b3", "opt19", "dataset"];
/// The `dataset` part may be empty (no `H_D` registered); the others may not.
const PART_DATASET: usize = 5;
const ARCHIVE_LABEL: &[u8] = b"tv/f8/step_archive";
const STMT_TAG: Tag = Tag::new(b"tv/f8/arch/stmt");
const PART_TAGS: [Tag; N_PARTS] = [
    Tag::new(b"tv/f8/arch/expect"),
    Tag::new(b"tv/f8/arch/main_0xb8"),
    Tag::new(b"tv/f8/arch/head_b3"),
    Tag::new(b"tv/f8/arch/layers_b3"),
    Tag::new(b"tv/f8/arch/opt19"),
    Tag::new(b"tv/f8/arch/dataset"),
];

/// 1 `0xF8` step: the statement and the 6 parts it is checked against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8StepArchive {
    pub stmt: Vec<u8>,
    pub expect: Vec<u8>,
    pub main_0xb8: Vec<u8>,
    pub head_b3: Vec<u8>,
    pub layers_b3: Vec<u8>,
    pub opt19: Vec<u8>,
    /// An encoded [`DatasetOpening`] of the batch digest, or empty.
    pub dataset: Vec<u8>,
}

impl F8StepArchive {
    pub fn parts(&self) -> [&[u8]; N_PARTS] {
        [&self.expect, &self.main_0xb8, &self.head_b3, &self.layers_b3, &self.opt19, &self.dataset]
    }

    pub fn parts_mut(&mut self) -> [&mut Vec<u8>; N_PARTS] {
        [&mut self.expect, &mut self.main_0xb8, &mut self.head_b3, &mut self.layers_b3, &mut self.opt19, &mut self.dataset]
    }

    /// The binding digest over the statement and every part, in wire order.
    pub fn seal(&self) -> [u8; 32] {
        let mut pd = [0u8; 32];
        pd[..8].copy_from_slice(ARCHIVE_MAGIC);
        pd[8..12].copy_from_slice(&ARCHIVE_VERSION.to_le_bytes());
        let mut ch = Blake3Chain::new(ARCHIVE_LABEL, MODE_H1K3E, FIELD_GF3, &pd);
        ch.absorb(STMT_TAG, &self.stmt);
        for (tag, p) in PART_TAGS.iter().zip(self.parts()) {
            ch.absorb(*tag, p);
        }
        ch.digest()
    }

    pub fn encode(&self) -> Vec<u8> {
        let n: usize = self.parts().iter().map(|p| 8 + p.len()).sum();
        let mut o = Vec::with_capacity(12 + self.stmt.len() + n + 32);
        o.extend_from_slice(ARCHIVE_MAGIC);
        o.extend_from_slice(&ARCHIVE_VERSION.to_le_bytes());
        o.extend_from_slice(&self.stmt);
        for p in self.parts() {
            o.extend_from_slice(&(p.len() as u64).to_le_bytes());
            o.extend_from_slice(p);
        }
        o.extend_from_slice(&self.seal());
        o
    }

    /// Strict inverse of [`Self::encode`]: magic, version, lengths, no
    /// trailing bytes, a strict dataset opening when present, and the seal.
    pub fn decode(b: &[u8]) -> StepRes<(Self, [u8; 32])> {
        let mut at = 0usize;
        let mut take = |n: usize| -> StepRes<&[u8]> {
            let end = at.checked_add(n).filter(|&e| e <= b.len()).ok_or_else(|| rf(NAME_ARCHIVE, "truncated archive"))?;
            let s = &b[at..end];
            at = end;
            Ok(s)
        };
        need(take(8)? == ARCHIVE_MAGIC, NAME_ARCHIVE, || "bad magic, owed TVF8STP2".into())?;
        let ver = u32::from_le_bytes(take(4)?.try_into().expect("4"));
        need(ver == ARCHIVE_VERSION, NAME_ARCHIVE, || format!("archive version {ver}, owed {ARCHIVE_VERSION}"))?;
        let stmt = take(F8_STMT_LEN)?.to_vec();
        let mut parts: Vec<Vec<u8>> = Vec::with_capacity(N_PARTS);
        for (i, name) in PART_NAMES.into_iter().enumerate() {
            let n = u64::from_le_bytes(take(8)?.try_into().expect("8"));
            let lo = u64::from(i != PART_DATASET);
            need(n >= lo && n <= MAX_PART, NAME_ARCHIVE, || format!("part {name}: {n} bytes, owed {lo} to {MAX_PART}"))?;
            parts.push(take(n as usize)?.to_vec());
        }
        let seal: [u8; 32] = take(32)?.try_into().expect("32");
        let rest = b.len() - at;
        need(rest == 0, NAME_ARCHIVE, || format!("{rest} trailing bytes"))?;
        let mut it = parts.into_iter();
        let mut next = || it.next().expect("6 parts");
        let a = F8StepArchive {
            stmt,
            expect: next(),
            main_0xb8: next(),
            head_b3: next(),
            layers_b3: next(),
            opt19: next(),
            dataset: next(),
        };
        if !a.dataset.is_empty() {
            DatasetOpening::decode(&a.dataset).map_err(|w| rf(NAME_ARCHIVE, format!("part dataset: {w}")))?;
        }
        need(a.seal() == seal, NAME_SEAL, || "binding digest differs from the archive bytes".into())?;
        Ok((a, seal))
    }
}

/// Separately versioned development archive containing the canonical 57-row
/// weight-gradient messages. Legacy `TVF8STP2` encoding/decoding is unchanged.
/// Presence or decoding of this section does not establish authentication;
/// the composed main proof must consume all 342 closing claims. Producer
/// FLOOR and embedding-scatter obligations remain open in this version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8WgradStepArchive {
    pub step: F8StepArchive,
    pub wgrads: B3WgradPayload,
}

pub const WGRAD_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP3";
pub const WGRAD_ARCHIVE_VERSION: u32 = 3;
const WGRAD_ARCHIVE_LABEL: &[u8] = b"tv/f8/wgrad_step_archive";
const WGRAD_TAG: Tag = Tag::new(b"tv/f8/arch/b3_wgrads");
pub const GRADIENT_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP4";
pub const GRADIENT_ARCHIVE_VERSION: u32 = 4;
const GRADIENT_ARCHIVE_LABEL: &[u8] = b"tv/f8/gradient_step_archive";
pub const HEAD_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP5";
pub const HEAD_ARCHIVE_VERSION: u32 = 5;
const HEAD_ARCHIVE_LABEL: &[u8] = b"tv/f8/head_step_archive";
pub const JOINED_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP6";
pub const JOINED_ARCHIVE_VERSION: u32 = 6;
const JOINED_ARCHIVE_LABEL: &[u8] = b"tv/f8/joined_step_archive";
pub const EXTENDED_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP7";
pub const EXTENDED_ARCHIVE_VERSION: u32 = 7;
const EXTENDED_ARCHIVE_LABEL: &[u8] = b"tv/f8/extended_backward_step_archive";
pub const OPERAND_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP8";
pub const OPERAND_ARCHIVE_VERSION: u32 = 8;
const OPERAND_ARCHIVE_LABEL: &[u8] = b"tv/f8/backward_operand_step_archive";
pub const B2_SILU_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STP9";
pub const B2_SILU_ARCHIVE_VERSION: u32 = 9;
const B2_SILU_ARCHIVE_LABEL: &[u8] = b"tv/f8/b2_silu_prime_step_archive";
pub const GNF_A17_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STPA";
pub const GNF_A17_ARCHIVE_VERSION: u32 = 10;
const GNF_A17_ARCHIVE_LABEL: &[u8] = b"tv/f8/gnf_a17_step_archive";
pub const X0_FRAC_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STPB";
pub const X0_FRAC_ARCHIVE_VERSION: u32 = 11;
const X0_FRAC_ARCHIVE_LABEL: &[u8] = b"tv/f8/x0_frac_step_archive";
pub const MASKED_ROW_ARCHIVE_MAGIC: &[u8; 8] = b"TVF8STPC";
pub const MASKED_ROW_ARCHIVE_VERSION: u32 = 12;
const MASKED_ROW_ARCHIVE_LABEL: &[u8] = b"tv/f8/masked_row_step_archive";
const NANO_DGRADS: usize = super::f8_contract::N_LAYERS * DGRADS_PER_LAYER;
const NANO_FORWARD_OPERANDS: usize = super::f8_contract::N_LAYERS
    * (super::b3_forward_operands::PER_LAYER + super::b3_normed_operands::PER_LAYER + 1);
const GRADIENT_TAG: Tag = Tag::new(b"tv/f8/arch/b3_gradient_bridge");

fn wgrad_archive_ident(version: u32) -> (&'static [u8; 8], &'static [u8]) {
    match version {
        MASKED_ROW_ARCHIVE_VERSION => (MASKED_ROW_ARCHIVE_MAGIC, MASKED_ROW_ARCHIVE_LABEL),
        X0_FRAC_ARCHIVE_VERSION => (X0_FRAC_ARCHIVE_MAGIC, X0_FRAC_ARCHIVE_LABEL),
        GNF_A17_ARCHIVE_VERSION => (GNF_A17_ARCHIVE_MAGIC, GNF_A17_ARCHIVE_LABEL),
        B2_SILU_ARCHIVE_VERSION => (B2_SILU_ARCHIVE_MAGIC, B2_SILU_ARCHIVE_LABEL),
        OPERAND_ARCHIVE_VERSION => (OPERAND_ARCHIVE_MAGIC, OPERAND_ARCHIVE_LABEL),
        EXTENDED_ARCHIVE_VERSION => (EXTENDED_ARCHIVE_MAGIC, EXTENDED_ARCHIVE_LABEL),
        JOINED_ARCHIVE_VERSION => (JOINED_ARCHIVE_MAGIC, JOINED_ARCHIVE_LABEL),
        HEAD_ARCHIVE_VERSION => (HEAD_ARCHIVE_MAGIC, HEAD_ARCHIVE_LABEL),
        GRADIENT_ARCHIVE_VERSION => (GRADIENT_ARCHIVE_MAGIC, GRADIENT_ARCHIVE_LABEL),
        WGRAD_ARCHIVE_VERSION => (WGRAD_ARCHIVE_MAGIC, WGRAD_ARCHIVE_LABEL),
        _ => unreachable!("only the versioned wgrad archives use this seal"),
    }
}

fn seal_with_messages(step: &F8StepArchive, messages: &[u8], bridge: Option<&[u8]>, version: u32) -> [u8; 32] {
    let (magic, label) = wgrad_archive_ident(version);
    let mut pd = [0u8; 32];
    pd[..8].copy_from_slice(magic);
    pd[8..12].copy_from_slice(&version.to_le_bytes());
    let mut ch = Blake3Chain::new(label, MODE_H1K3E, FIELD_GF3, &pd);
    ch.absorb(STMT_TAG, &step.stmt);
    for (tag, part) in PART_TAGS.iter().zip(step.parts()) {
        ch.absorb(*tag, part);
    }
    ch.absorb(WGRAD_TAG, messages);
    if let Some(bridge) = bridge {
        ch.absorb(GRADIENT_TAG, bridge);
    }
    ch.digest()
}

fn encode_wgrad_archive(step: &F8StepArchive, wgrads: &B3WgradPayload, bridge: Option<&[u8]>, version: u32) -> StepRes<Vec<u8>> {
    need(step.stmt.len() == F8_STMT_LEN, NAME_ARCHIVE, || "wrong statement length".into())?;
    let (magic, _) = wgrad_archive_ident(version);
    let messages = wgrads.encode().map_err(|e| rf(NAME_WGRADS, format!("encode: {e}")))?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(magic);
    bytes.extend_from_slice(&version.to_le_bytes());
    bytes.extend_from_slice(&step.stmt);
    for (i, part) in step.parts().into_iter().enumerate() {
        let lo = usize::from(i != PART_DATASET);
        need(part.len() >= lo && part.len() as u64 <= MAX_PART, NAME_ARCHIVE, || {
            format!("part {}: length outside its bound", PART_NAMES[i])
        })?;
        bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part);
    }
    bytes.extend_from_slice(&(messages.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&messages);
    if let Some(bridge) = bridge {
        bytes.extend_from_slice(&(bridge.len() as u64).to_le_bytes());
        bytes.extend_from_slice(bridge);
    }
    bytes.extend_from_slice(&seal_with_messages(step, &messages, bridge, version));
    Ok(bytes)
}

fn decode_wgrad_archive(bytes: &[u8], expected_version: u32) -> StepRes<(F8WgradStepArchive, Option<GradientBridgePayload>, [u8; 32])> {
    let mut at = 0usize;
    let mut take = |n: usize| -> StepRes<&[u8]> {
        let end = at.checked_add(n).filter(|&end| end <= bytes.len())
            .ok_or_else(|| rf(NAME_ARCHIVE, "truncated archive"))?;
        let result = &bytes[at..end];
        at = end;
        Ok(result)
    };
    let (magic, _) = wgrad_archive_ident(expected_version);
    need(take(8)? == magic, NAME_ARCHIVE, || format!("bad magic, owed TVF8STP{expected_version}"))?;
    let version = u32::from_le_bytes(take(4)?.try_into().expect("4"));
    need(version == expected_version, NAME_ARCHIVE, || {
        format!("archive version {version}, owed {expected_version}")
    })?;
    let stmt = take(F8_STMT_LEN)?.to_vec();
    let mut parts = Vec::with_capacity(N_PARTS);
    for (i, name) in PART_NAMES.into_iter().enumerate() {
        let n = u64::from_le_bytes(take(8)?.try_into().expect("8"));
        let lo = u64::from(i != PART_DATASET);
        need(n >= lo && n <= MAX_PART, NAME_ARCHIVE, || {
            format!("part {name}: {n} bytes, owed {lo} to {MAX_PART}")
        })?;
        parts.push(take(n as usize)?.to_vec());
    }
    let n = u64::from_le_bytes(take(8)?.try_into().expect("8"));
    let expected = b3_wgrad_wire::encoded_len().map_err(|e| rf(NAME_WGRADS, format!("plan: {e}")))?;
    need(n == expected as u64 && n <= b3_wgrad_wire::MAX_ENCODED_BYTES as u64, NAME_ARCHIVE, || {
        format!("part b3_wgrads: {n} bytes, owed {expected}")
    })?;
    let messages = take(expected)?;
    let wgrads = B3WgradPayload::decode(messages).map_err(|e| rf(NAME_WGRADS, format!("decode: {e}")))?;
    let bridge_bytes = if expected_version >= GRADIENT_ARCHIVE_VERSION {
        let n = u64::from_le_bytes(take(8)?.try_into().expect("8"));
        need(n > 0 && n <= MAX_BRIDGE_BYTES as u64, NAME_ARCHIVE, || {
            format!("part gradient_bridge: {n} bytes outside its bound")
        })?;
        Some(take(n as usize)?)
    } else {
        None
    };
    let seal: [u8; 32] = take(32)?.try_into().expect("32");
    need(at == bytes.len(), NAME_ARCHIVE, || format!("{} trailing bytes", bytes.len() - at))?;
    let mut parts = parts.into_iter();
    let mut next = || parts.next().expect("six bounded parts");
    let archive = F8WgradStepArchive {
        step: F8StepArchive {
            stmt, expect: next(), main_0xb8: next(), head_b3: next(), layers_b3: next(),
            opt19: next(), dataset: next(),
        },
        wgrads,
    };
    if !archive.step.dataset.is_empty() {
        DatasetOpening::decode(&archive.step.dataset)
            .map_err(|e| rf(NAME_ARCHIVE, format!("part dataset: {e}")))?;
    }
    need(seal_with_messages(&archive.step, messages, bridge_bytes, expected_version) == seal, NAME_SEAL, || {
        "binding digest differs from the archive bytes".into()
    })?;
    let bridge = bridge_bytes.map(|bytes| {
        GradientBridgePayload::decode(bytes).map_err(|e| rf(NAME_GRADIENT_BRIDGE, format!("decode: {e}")))
    }).transpose()?;
    need(archive_version(true, bridge.as_ref()) == expected_version, NAME_ARCHIVE, || {
        "gradient bridge inventory does not match the archive version".into()
    })?;
    Ok((archive, bridge, seal))
}

impl F8WgradStepArchive {
    pub fn seal(&self) -> StepRes<[u8; 32]> {
        let messages = self.wgrads.encode().map_err(|e| rf(NAME_WGRADS, format!("encode: {e}")))?;
        Ok(seal_with_messages(&self.step, &messages, None, WGRAD_ARCHIVE_VERSION))
    }

    /// The six legacy parts followed by the B3 weight-gradient messages.
    pub fn encode(&self) -> StepRes<Vec<u8>> {
        encode_wgrad_archive(&self.step, &self.wgrads, None, WGRAD_ARCHIVE_VERSION)
    }

    pub fn decode(bytes: &[u8]) -> StepRes<(Self, [u8; 32])> {
        let (archive, _, seal) = decode_wgrad_archive(bytes, WGRAD_ARCHIVE_VERSION)?;
        Ok((archive, seal))
    }
}

/// Development archive with mandatory GEMM, producer FLOOR and scatter messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8GradientStepArchive {
    pub step: F8StepArchive,
    pub wgrads: B3WgradPayload,
    pub gradient_bridge: GradientBridgePayload,
}

impl F8GradientStepArchive {
    pub fn seal(&self) -> StepRes<[u8; 32]> {
        let messages = self.wgrads.encode().map_err(|e| rf(NAME_WGRADS, format!("encode: {e}")))?;
        let bridge = self.gradient_bridge.encode().map_err(|e| rf(NAME_GRADIENT_BRIDGE, format!("encode: {e}")))?;
        Ok(seal_with_messages(&self.step, &messages, Some(&bridge), archive_version(true, Some(&self.gradient_bridge))))
    }

    pub fn encode(&self) -> StepRes<Vec<u8>> {
        let bridge = self.gradient_bridge.encode().map_err(|e| rf(NAME_GRADIENT_BRIDGE, format!("encode: {e}")))?;
        encode_wgrad_archive(&self.step, &self.wgrads, Some(&bridge), archive_version(true, Some(&self.gradient_bridge)))
    }

    pub fn decode(bytes: &[u8]) -> StepRes<(Self, [u8; 32])> {
        let version = if bytes.starts_with(MASKED_ROW_ARCHIVE_MAGIC) {
            MASKED_ROW_ARCHIVE_VERSION
        } else if bytes.starts_with(X0_FRAC_ARCHIVE_MAGIC) {
            X0_FRAC_ARCHIVE_VERSION
        } else if bytes.starts_with(GNF_A17_ARCHIVE_MAGIC) {
            GNF_A17_ARCHIVE_VERSION
        } else if bytes.starts_with(B2_SILU_ARCHIVE_MAGIC) {
            B2_SILU_ARCHIVE_VERSION
        } else if bytes.starts_with(OPERAND_ARCHIVE_MAGIC) {
            OPERAND_ARCHIVE_VERSION
        } else if bytes.starts_with(EXTENDED_ARCHIVE_MAGIC) {
            EXTENDED_ARCHIVE_VERSION
        } else if bytes.starts_with(JOINED_ARCHIVE_MAGIC) {
            JOINED_ARCHIVE_VERSION
        } else if bytes.starts_with(HEAD_ARCHIVE_MAGIC) {
            HEAD_ARCHIVE_VERSION
        } else {
            GRADIENT_ARCHIVE_VERSION
        };
        let (archive, gradient_bridge, seal) = decode_wgrad_archive(bytes, version)?;
        let gradient_bridge = gradient_bridge.ok_or_else(|| rf(NAME_ARCHIVE, "missing gradient bridge"))?;
        Ok((Self { step: archive.step, wgrads: archive.wgrads, gradient_bridge }, seal))
    }
}

/// Development dispatch preserving the legacy decoder and its exact wire.
pub fn decode_step_archive(bytes: &[u8]) -> StepRes<(F8StepArchive, Option<B3WgradPayload>, [u8; 32])> {
    if bytes.starts_with(WGRAD_ARCHIVE_MAGIC) {
        let (archive, seal) = F8WgradStepArchive::decode(bytes)?;
        Ok((archive.step, Some(archive.wgrads), seal))
    } else {
        let (archive, seal) = F8StepArchive::decode(bytes)?;
        Ok((archive, None, seal))
    }
}

/// Decode any current step archive, keeping the new section separate from
/// both legacy formats.
pub fn decode_step_archive_with_gradient_bridge(bytes: &[u8]) -> StepRes<(F8StepArchive, Option<B3WgradPayload>, Option<GradientBridgePayload>, [u8; 32])> {
    if bytes.starts_with(GRADIENT_ARCHIVE_MAGIC) || bytes.starts_with(HEAD_ARCHIVE_MAGIC)
        || bytes.starts_with(JOINED_ARCHIVE_MAGIC) || bytes.starts_with(EXTENDED_ARCHIVE_MAGIC)
        || bytes.starts_with(OPERAND_ARCHIVE_MAGIC) || bytes.starts_with(B2_SILU_ARCHIVE_MAGIC)
        || bytes.starts_with(GNF_A17_ARCHIVE_MAGIC) || bytes.starts_with(X0_FRAC_ARCHIVE_MAGIC)
        || bytes.starts_with(MASKED_ROW_ARCHIVE_MAGIC)
    {
        let (archive, seal) = F8GradientStepArchive::decode(bytes)?;
        Ok((archive.step, Some(archive.wgrads), Some(archive.gradient_bridge), seal))
    } else {
        let (step, wgrads, seal) = decode_step_archive(bytes)?;
        Ok((step, wgrads, None, seal))
    }
}

/// Re-encode a regression-control fixture using the same sections as the
/// original archive. Never substitute the legacy encoder for a gradient proof.
#[cfg(any(test, feature = "test-support"))]
pub fn encode_control_archive(
    step: F8StepArchive,
    messages: Option<B3WgradPayload>,
    bridge: Option<GradientBridgePayload>,
) -> StepRes<Vec<u8>> {
    match (messages, bridge) {
        (Some(wgrads), Some(gradient_bridge)) => F8GradientStepArchive { step, wgrads, gradient_bridge }.encode(),
        (Some(wgrads), None) => F8WgradStepArchive { step, wgrads }.encode(),
        (None, None) => Ok(step.encode()),
        (None, Some(_)) => Err(rf(NAME_ARCHIVE, "gradient bridge without weight gradients")),
    }
}

/// The archive's `dataset` part against the pinned root `H_D`: it must open
/// the statement's batch digest at 1 slot of the registered tree.
pub fn verify_dataset_part(part: &[u8], s: &F8StepStatement, root: &[u8; 32]) -> StepRes<u64> {
    need(!part.is_empty(), NAME_DATASET, || "H_D is pinned but the archive holds no dataset opening".into())?;
    dm::verify_opening(part, &s.batch_digest, u32::from(s.shape.seq), root).map_err(|w| rf(NAME_DATASET, w))
}

/// True when `b` starts with the archive magic.
pub fn is_archive(b: &[u8]) -> bool {
    b.starts_with(ARCHIVE_MAGIC) || b.starts_with(WGRAD_ARCHIVE_MAGIC) || b.starts_with(GRADIENT_ARCHIVE_MAGIC)
        || b.starts_with(HEAD_ARCHIVE_MAGIC) || b.starts_with(JOINED_ARCHIVE_MAGIC) || b.starts_with(EXTENDED_ARCHIVE_MAGIC)
        || b.starts_with(OPERAND_ARCHIVE_MAGIC) || b.starts_with(B2_SILU_ARCHIVE_MAGIC)
        || b.starts_with(GNF_A17_ARCHIVE_MAGIC) || b.starts_with(X0_FRAC_ARCHIVE_MAGIC)
        || b.starts_with(MASKED_ROW_ARCHIVE_MAGIC)
}

// ---- Public digests the prover and the verifier share

fn chain(label: &[u8]) -> Blake3Chain {
    Blake3Chain::new(label, MODE_H1K3E, FIELD_GF3, &[0u8; 32])
}

/// The batch digest of the step's 256 token ids (the `tv/m2/batch` form).
pub fn batch_digest(tokens: &[u32]) -> [u8; 32] {
    let mut c = chain(b"tv/m2/batch");
    let b: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    c.absorb(Tag::new(b"tokens"), &b);
    c.digest()
}

/// The digest of the `0xB8` forward statement (its canonical bytes).
pub fn fwd_stmt_digest(stmt: &SoundInferenceStatement) -> [u8; 32] {
    let mut c = chain(b"tv/f8/fwd_stmt");
    c.absorb(Tag::new(b"stmt"), &stmt.to_bytes());
    c.digest()
}

// ---- Single-step statement pins (the per-step half of the handoff)

/// Largest step index (and AdamW step) a statement may claim; bounds the
/// `beta^t` loop of `adam_hyper`.
pub const MAX_STEP_T: u32 = 1 << 20;

fn check_stmt_byte(ver: u8, design: u8, mode: F8Mode) -> StepRes<()> {
    match mode {
        F8Mode::Record => {
            need(!is_part_f(ver), NAME_STMT, || format!("statement byte {ver:#04x} is DEV, not of record"))?;
            Err(rf(
                NAME_STMT,
                format!("no record statement byte admits design {design:#04x} (got {ver:#04x}); backward-to-optimizer authentication is incomplete"),
            ))
        }
        F8Mode::Dev => need(is_part_f(ver), NAME_STMT, || format!("statement byte {ver:#04x} is not 0xf4 or 0xf5")),
    }
}

/// The pins of 1 statement in `mode`, before any proof is opened.
pub fn check_statement(s: &F8StepStatement, mode: F8Mode) -> StepRes<()> {
    need(is_m1_step_design(s.design), NAME_STMT, || format!("design {:#04x}, owed 0xf8 or 0xf9", s.design))?;
    check_stmt_byte(s.stmt_version, s.design, mode)?;
    need(s.recipe == f8::RECIPE_VERSION, NAME_STMT, || format!("recipe {:?}, owed {:?}", s.recipe, f8::RECIPE_VERSION))?;
    need(s.shape == f8::NANO_SHAPE, NAME_STMT, || format!("shape {:?} is not Llama Nano 8M", s.shape))?;
    need(s.rope == f8::NANO_ROPE, NAME_STMT, || format!("RoPE pins {:?} are not Llama 3.2's", s.rope))?;
    need(s.hyper == f8::NANO_HYPER, NAME_STMT, || format!("hyper words {:08x?} differ from the recipe", s.hyper))?;
    let n = (s.n_trainable, s.n_trainable_params);
    need(n == (f8::N_TRAINABLE as u8, f8::N_TRAINABLE_PARAMS as u32), NAME_STMT, || format!("{n:?} trainable, owed 57"))?;
    let layout = f8::nano_layout_digest().map_err(F8StepRefusal::from)?;
    need(s.layout_digest == layout, NAME_STMT, || "MR14 layout digest is not the 6.2 layout".into())?;
    need(s.gamma_frozen && s.gain_word == f8::GAIN_WORD, NAME_STMT, || format!("gamma frozen {} gain word {:#010x}", s.gamma_frozen, s.gain_word))?;
    need((1..=MAX_STEP_T).contains(&s.step_index), NAME_STMT, || format!("step index {} off 1..={MAX_STEP_T}", s.step_index))?;
    let z = [0u8; 32];
    let roots = [s.batch_digest, s.or14_in_root, s.or14_out_root, s.mr14_in_root, s.fwd_stmt_digest, s.bwd_stmt_digest];
    need(roots.iter().all(|r| *r != z), NAME_STMT, || "a zero batch digest, root or statement digest".into())?;
    need(s.or14_in_root != s.or14_out_root, NAME_STMT, || "OR14_in = OR14_out".into())
}

// ---- The 0xB8 pipeline (`zkml_verify_file --b3-full`)

/// `(n_s_vars, n_model_vars, n_ff_vars, n_dim_vars, n_q_heads, n_kv_heads, n_vocab_vars)`.
const NANO_DIMS: (usize, usize, usize, usize, usize, usize, usize) = (8, 8, 10, 6, 4, 1, 12);
const NANO_V4_SHAPE: (u32, u32, u32) = (1, 256, 8);
const NANO_SEQ: usize = 256;
const NANO_VOCAB: u32 = 4096;
const ROPE_THETA: f64 = 500_000.0;
const ROPE_LLAMA3: (f64, f64, f64, usize) = (32.0, 1.0, 4.0, 8192);
/// Substrings the backward open line must carry.
const BWD_LINE_PINS: [&str; 5] = ["waivers=0", " 0 pending views", "head_normed_fwd_tie", "168/168 layer forward-point ties", "conditions open (7)"];

fn same_f64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn ok_or(ok: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why()) }
}

/// The RoPE table digest of Llama 3.2 at the Nano shape, for the 2 CR grids.
fn nano_rope_format(digest: &[u8; 32]) -> Option<RopeTableFormat> {
    let (factor, low_freq_factor, high_freq_factor, original_max_position) = ROPE_LLAMA3;
    let scaling = Llama3RopeScaling { factor, low_freq_factor, high_freq_factor, original_max_position };
    [RopeTableFormat::Fp8Cr, RopeTableFormat::Bf16Cr].into_iter().find(|&table_format| {
        let cfg = RopeConfig { n_seq_vars: NANO_DIMS.0, n_dim_vars: NANO_DIMS.3, q_base: 0, theta_base: ROPE_THETA, llama3_scaling: Some(scaling), table_format };
        let spec = cfg.spec();
        spec.cr_unproven == 0 && crate::stmt_v13::rope_digest(&spec) == *digest
    })
}

/// Policy fields of the archived expectation, pinned to Llama Nano 8M.
fn pin_expectation(e: &ModelExpectation) -> Result<String, String> {
    let d = &e.dims;
    let dims = (d.n_s_vars, d.n_model_vars, d.n_ff_vars, d.n_dim_vars, d.n_q_heads, d.n_kv_heads, d.n_vocab_vars);
    ok_or(dims == NANO_DIMS, || format!("expectation dims {dims:?} are not Llama Nano 8M {NANO_DIMS:?}"))?;
    ok_or(e.layers.len() == NANO_V4_SHAPE.2 as usize, || format!("expectation has {} layers, not {}", e.layers.len(), NANO_V4_SHAPE.2))?;
    let r = &e.rope;
    ok_or((r.n_seq_vars, r.n_dim_vars, r.q_base) == (NANO_DIMS.0, NANO_DIMS.3, 0), || {
        format!("RoPE shape ({}, {}, {}) is not (8, 6, 0)", r.n_seq_vars, r.n_dim_vars, r.q_base)
    })?;
    ok_or(same_f64(r.theta_base, ROPE_THETA), || format!("RoPE theta_base {} is not Llama 3.2's {ROPE_THETA}", r.theta_base))?;
    let l3 = r.llama3_scaling.map(|(a, b, c, o)| (a.to_bits(), b.to_bits(), c.to_bits(), o));
    let want = (ROPE_LLAMA3.0.to_bits(), ROPE_LLAMA3.1.to_bits(), ROPE_LLAMA3.2.to_bits(), ROPE_LLAMA3.3);
    ok_or(l3 == Some(want), || format!("RoPE scaling {:?} is not Llama 3.2's {ROPE_LLAMA3:?}", r.llama3_scaling))?;
    ok_or(e.profile == Profile::PrivateWeights, || format!("profile {:?} is not private weights", e.profile))?;
    ok_or(e.pin == PinMode::Registered, || format!("pin mode {:?} is not registered", e.pin))?;
    let epoch = zkml_verifier::wire::SOUNDNESS_EPOCH;
    ok_or(e.min_soundness_epoch == epoch, || format!("soundness epoch {} is not {epoch}", e.min_soundness_epoch))?;
    let pcs = pcs_floor_pins(e.min_pcs_queries)?;
    let design = e.layer_design().0;
    ok_or(is_m1_chain_design(design), || format!("layer design {design:#04x} is not 0xb8 or 0xb9"))?;
    training_output_ok(e.eos_ids.len(), e.response.len())?;
    let toks = e.token_ids.as_ref().ok_or("the expectation names no token ids")?;
    ok_or(toks.len() == NANO_SEQ && toks.iter().all(|&t| t < NANO_VOCAB), || {
        format!("expectation has {} token ids, not {NANO_SEQ} below {NANO_VOCAB}", toks.len())
    })?;
    let pins = e.v4_pins().ok_or("the expectation has no version-4 pins")?;
    ok_or(pins.mode == MODE_7 && pins.shape == NANO_V4_SHAPE, || {
        format!("v4 pins mode {} shape {:?} are not mode 7 {NANO_V4_SHAPE:?}", pins.mode, pins.shape)
    })?;
    let svr = e.statement_version();
    ok_or(svr.stmt_version == STMT_DEV, || format!("statement byte {:#04x} is not {STMT_DEV:#04x}", svr.stmt_version))?;
    let sb = svr.sb13.as_ref().ok_or("the statement has no SB13 block")?;
    ok_or(sb.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448, || format!("fp8 grid {:#04x} is not OCP 448", sb.fp8_grid))?;
    ok_or(same_f64(sb.rope_theta, ROPE_THETA), || format!("SB13 rope_theta {} is not {ROPE_THETA}", sb.rope_theta))?;
    let sl3 = sb.llama3.map(|(a, b, c, o)| (a.to_bits(), b.to_bits(), c.to_bits(), o as usize));
    ok_or(sl3 == Some(want), || format!("SB13 llama3 {:?} is not {ROPE_LLAMA3:?}", sb.llama3))?;
    ok_or(sb.weights_sha256 == [0u8; 32], || "SB13 row 6 must be 32 zero bytes under private weights".into())?;
    let fmt = nano_rope_format(&sb.rope_table_digest).ok_or("SB13 RoPE table digest is not the recomputed Llama 3.2 Nano table")?;
    ok_or(r.table_format == fmt as u8, || format!("RoPE table format {} differs from the digest's {fmt:?}", r.table_format))?;
    Ok(format!(
        "dims=nano8m rope=llama3.2(theta {ROPE_THETA}, {fmt:?}) profile=private-weights pin=registered stmt_byte={:#04x} design={design:#04x} {pcs} response=[]",
        svr.stmt_version
    ))
}

/// Settled C2' queries at rate 1/4 (`t0`) and per rate-1/8 round (`tt`).
pub const C2P_T0: u32 = 189;
pub const C2P_TT: u32 = 155;

/// TV-C01: the expectation's version-4 query floor is exactly
/// [`MIN_PCS_QUERIES`] (the v4 header label), and the settled C2' rule gives
/// `t0 = 189`, `tt = 155`, so `t0 + 3 tt = 654` and `t0 + 4 tt = 809`.
pub fn pcs_floor_pins(min_pcs_queries: usize) -> Result<String, String> {
    ok_or(min_pcs_queries == MIN_PCS_QUERIES, || format!("PCS query floor {min_pcs_queries}, owed exactly {MIN_PCS_QUERIES}"))?;
    let (t0, tt) = (query_count(SETTLED.sec_bits, SETTLED.rate0), query_count(SETTLED.sec_bits, SETTLED.rate_tail));
    ok_or((t0, tt) == (C2P_T0, C2P_TT), || format!("settled C2' queries t0 {t0} tt {tt}, owed {C2P_T0} and {C2P_TT}"))?;
    Ok(format!("v4_hdr_q={MIN_PCS_QUERIES} queries_settled=(t0={t0},tt={tt},r3={},r4={})", t0 + 3 * tt, t0 + 4 * tt))
}

/// A training step proves the logits but reveals no token: no response and
/// no EOS list (the argmax stays hidden).
fn training_output_ok(n_eos: usize, n_response: usize) -> Result<(), String> {
    ok_or(n_eos == 0 && n_response == 0, || {
        format!("the step proof emits {n_response} tokens and {n_eos} EOS ids, owed 0 and 0 (argmax hidden)")
    })
}

/// The backward statement of the section tail, checked against Nano's canonical one.
fn derive_bwd_statement(sec: &[u8]) -> Result<([u8; 32], String), String> {
    let q = (8..sec.len().saturating_sub(7))
        .find(|&q| sec[q..q + 8] == CHAIN_MAGIC && u64::from_le_bytes(sec[q - 8..q].try_into().expect("8")) == (sec.len() - q) as u64)
        .ok_or("no TVBWDCH2 payload at the section end")?;
    let p = M1BwdChainPayload::decode(&sec[q..]).map_err(|e| format!("TVBWDCH2 payload: {e:?}"))?;
    ok_or(p.shape == NANO_V4_SHAPE && p.gains, || format!("backward shape {:?} gains {} are not {NANO_V4_SHAPE:?} with gains", p.shape, p.gains))?;
    ok_or(p.loss_mask == LossMask::Full, || "backward loss mask is not Full".into())?;
    ok_or(p.ds_scales == DsScales::default(), || format!("backward ds scales {:?} are not the default", p.ds_scales))?;
    let ce = ce_scale(&LossMask::Full, NANO_V4_SHAPE.1).map_err(|r| r.why)?;
    ok_or(p.ce_scale == ce, || format!("backward CE scale n={} is not n={}", p.ce_scale.n, ce.n))?;
    ok_or(p.adamw_mr_next.is_none(), || "backward statement names a next model root".into())?;
    let nf = p.layer_rf_fracs.len();
    ok_or(nf == 2 * NANO_V4_SHAPE.2 as usize, || format!("{nf} layer rf fracs, not 16"))?;
    Ok((p.statement_digest(), format!("loss_mask=Full ce_n={} ds_scales=0 final_rf_frac={}", ce.n, p.final_rf_frac)))
}

/// A 0600 file at an unpredictable path, unlinked on drop.
struct TempProof(PathBuf);

impl TempProof {
    fn new(bytes: &[u8]) -> Result<Self, String> {
        use std::hash::{BuildHasher, Hasher};
        use std::os::unix::fs::OpenOptionsExt;
        let dir = if std::path::Path::new("/dev/shm").is_dir() { PathBuf::from("/dev/shm") } else { std::env::temp_dir() };
        for _ in 0..16 {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u32(std::process::id());
            h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
            let p = dir.join(format!("tv_f8_step_{:016x}.zkp", h.finish()));
            match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&p) {
                Ok(mut f) => {
                    let t = TempProof(p);
                    f.write_all(bytes).map_err(|e| format!("write temp proof: {e}"))?;
                    return Ok(t);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create temp proof: {e}")),
            }
        }
        Err("no free temp proof name".into())
    }
    fn path(&self) -> String {
        self.0.to_string_lossy().to_string()
    }
}

impl Drop for TempProof {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What the verified `0xB8` proof and its 2 B.3 sections fix.
#[derive(Clone, Debug)]
pub struct B8Facts {
    pub batch: [u8; 32],
    pub mr14: [u8; 32],
    pub br14: [u8; 32],
    /// The expectation's layer design (`0xB8` or `0xB9`).
    pub design: u8,
    pub fwd: [u8; 32],
    pub bwd: [u8; 32],
    pub leaves: Vec<LeafFracs>,
    pub w_unemb_frac: u32,
    pub stmt_version: u8,
    pub pins: String,
    pub bwd_stmt: String,
    pub bwd_line: String,
    pub head_line: String,
    pub layers_line: String,
    /// Zero for legacy parts; 342 only after the composed main proof has
    /// authenticated the version-3 section's complete closing inventory.
    pub wgrad_claims_checked: usize,
    pub floor_br14_blocks: usize,
    pub scatter_bridge_checked: bool,
    pub attention_numerator_heads_checked: usize,
    pub a17_scale_slices_checked: usize,
    pub layer_row_scales_checked: usize,
    pub loss_numerators_checked: bool,
    pub mlp_up_layers_checked: usize,
    pub forward_operands_checked: usize,
    pub b2_silu_prime_checked: usize,
    pub gnf_a17_checked: usize,
    pub x0_frac_checked: usize,
    pub masked_row_checked: bool,
    pub operand_grids_checked: usize,
    pub dgrad_gemms_checked: usize,
    pub dgrad_model_claims_checked: usize,
    pub ms: f64,
}

impl B8Facts {
    /// The 57 PubST scales the forward owes the optimizer.
    pub fn pub_st(&self) -> StepRes<PubSt> {
        f8::build_pub_st(&self.leaves, self.w_unemb_frac).map_err(|r| rf(NAME_PUB_ST, format!("forward leaf fracs: {}", r.line())))
    }

    /// 1 machine-readable line for the prover (no secret field).
    pub fn facts_line(&self) -> StepRes<String> {
        let st = self.pub_st()?;
        let sc: Vec<String> = st.scales.iter().map(|s| s.to_string()).collect();
        Ok(format!(
            "TV_F8_B8_FACTS batch={} mr14={} fwd={} bwd={} w_unemb_frac={} stmt_byte={:#04x} scales={} br14={} design={:#04x}",
            hex(&self.batch),
            hex(&self.mr14),
            hex(&self.fwd),
            hex(&self.bwd),
            self.w_unemb_frac,
            self.stmt_version,
            sc.join(","),
            hex(&self.br14),
            self.design
        ))
    }
}

static B8_RAN: AtomicBool = AtomicBool::new(false);

struct WgradStageGuard;

impl Drop for WgradStageGuard {
    fn drop(&mut self) {
        super::m1_bwd_chain::clear_nano_wgrads();
        super::b3_ce_numerators::scope::clear_pending();
    }
}

fn classify(r: &str) -> &'static str {
    if r.contains(layers_b3::NAME_LAYERS_B3) {
        NAME_LAYERS
    } else if r.contains(head_b3::NAME_HEAD_B3) {
        NAME_HEAD
    } else {
        NAME_MAIN
    }
}

/// The `0xB8` proof with both B.3 sections, in this process (at most once).
pub fn verify_b8_parts(expect: &[u8], main: &[u8], head: &[u8], layers: &[u8]) -> StepRes<B8Facts> {
    verify_b8_parts_with_wgrads(expect, main, head, layers, None)
}

/// The guarded development path with optional version-3 wgrad messages. The
/// BR14 root comes from the main proof's installed, pinned header, never from
/// the wgrad message. Success still leaves producer floors and scatter open.
pub fn verify_b8_parts_with_wgrads(
    expect: &[u8], main: &[u8], head: &[u8], layers: &[u8],
    wgrads: Option<B3WgradPayload>,
) -> StepRes<B8Facts> {
    verify_b8_parts_with_gradient_bridge(expect, main, head, layers, wgrads, None)
}

/// Verify the backward step and its optional authenticated gradient producers.
pub fn verify_b8_parts_with_gradient_bridge(
    expect: &[u8], main: &[u8], head: &[u8], layers: &[u8],
    wgrads: Option<B3WgradPayload>,
    gradient_bridge: Option<GradientBridgePayload>,
) -> StepRes<B8Facts> {
    let has_gradient_bridge = gradient_bridge.is_some();
    let has_head_norms = gradient_bridge.as_ref().is_some_and(|p| p.head_norms.is_some());
    let has_joined_backward = gradient_bridge.as_ref().and_then(|p| p.head_norms.as_ref())
        .is_some_and(|p| p.joined.is_some());
    let has_attention_numerators = gradient_bridge.as_ref().and_then(GradientBridgePayload::attention_numerators).is_some();
    let has_a17_scales = gradient_bridge.as_ref().and_then(GradientBridgePayload::a17_scales).is_some();
    let has_loss_numerators = gradient_bridge.as_ref().and_then(GradientBridgePayload::loss_numerators).is_some();
    let has_mlp_up = gradient_bridge.as_ref().and_then(GradientBridgePayload::up_values).is_some();
    let has_backward_operands = gradient_bridge.as_ref().and_then(GradientBridgePayload::dgrad).is_some();
    let has_b2_silu_prime = gradient_bridge.as_ref().and_then(GradientBridgePayload::b2_silu_prime).is_some();
    let has_gnf_a17 = gradient_bridge.as_ref().and_then(GradientBridgePayload::gnf_a17).is_some();
    let has_masked_row = gradient_bridge.as_ref().is_some_and(GradientBridgePayload::masked_row);
    let has_x0_frac = gradient_bridge.as_ref().and_then(GradientBridgePayload::x0_frac).is_some();
    need(!has_gradient_bridge || wgrads.is_some(), NAME_GRADIENT_BRIDGE, || "weight-gradient messages are required for the gradient bridge".into())?;
    need(!B8_RAN.swap(true, Ordering::SeqCst), NAME_ONE_STEP, || "this process already ran a 0xB8 verification".into())?;
    super::m1_bwd_chain::clear_nano_wgrads();
    super::b3_ce_numerators::scope::clear_pending();
    let _wgrad_guard = WgradStageGuard;
    let main_rf = |why: String| rf(NAME_MAIN, why);
    let e = ModelExpectation::from_bytes(expect).map_err(|e| rf(NAME_EXPECT, format!("decode: {e:?}")))?;
    crate::privacy_profile::adopt(e.profile).map_err(|w| rf(NAME_EXPECT, w))?;
    let pins = pin_expectation(&e).map_err(|w| rf(NAME_EXPECT, w))?;
    let tmp = TempProof::new(main).map_err(main_rf)?;
    let tmp_s = tmp.path();
    let (sec, _) = crate::skel::read_section_file(&tmp_s).map_err(|e| rf(NAME_MAIN, format!("section: {e}")))?;
    let (bwd, bwd_stmt) = derive_bwd_statement(&sec).map_err(main_rf)?;
    drop(sec);
    let svr = e.statement_version();
    if let Some(line) = dev_statement_refusal_line(svr.stmt_version) {
        return Err(rf(NAME_MAIN, line));
    }
    svr.port_ok().map_err(|w| rf(NAME_MAIN, format!("statement version: {w}")))?;
    crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448).map_err(|_| rf(NAME_MAIN, "fp8 grid already set"))?;
    let design = e.layer_design();
    need(!has_x0_frac || is_declared_weight_fracs_design(design.0), NAME_DECLARED_FRACS, || {
        "the embedding fraction proof needs the declared inner weight-frac design".into()
    })?;
    design.allowed_at(svr.stmt_version).map_err(|w| rf(NAME_MAIN, format!("layer design: {w}")))?;
    let stages = crate::skel::Stages::from_design(design);
    crate::skel::v4v::bwd::route_ok(stages, svr.stmt_version).map_err(|w| rf(NAME_MAIN, format!("layer design: {w}")))?;
    need(stages.bwd && stages.chain, NAME_MAIN, || "the step proof must be design full,c2p,bwd,chain".into())?;
    head_b3::stage(head).map_err(|w| rf(NAME_HEAD, w))?;
    layers_b3::stage(layers).map_err(|w| rf(NAME_LAYERS, w))?;
    let sb = zkml_verifier::statement_v13::first_absorb_any_design(svr.stmt_version, svr.sb13.as_ref(), svr.n_g, design)
        .map_err(|w| rf(NAME_MAIN, format!("statement version: {w}")))?;
    crate::skel::adopt(stages, svr.stmt_version, sb).map_err(main_rf)?;
    crate::skel::layer_profile_ok().map_err(main_rf)?;
    let has = crate::skel::has_section(&tmp_s).map_err(|e| rf(NAME_MAIN, e.to_string()))?;
    need(has, NAME_MAIN, || "no new-design section".into())?;
    need(base_version(svr.stmt_version) == STMT_V14, NAME_MAIN, || "not a version-4 statement".into())?;
    let doors = crate::skel::v4v::Doors::TrainingDev;
    let (stmt, streamed) = crate::skel::v4v::open_v4(&tmp_s, &svr, Some(design), e.v4_pins(), doors).map_err(|r| rf(NAME_MAIN, r.line()))?;
    crate::skel::v4drv::pin_bwd_statement(bwd);
    need(stmt.shape_ok_for_design(Some(design)), NAME_MAIN, || "statement shape".into())?;
    need(stmt.response.is_empty(), NAME_MAIN, || format!("the step statement reveals {} tokens (argmax hidden)", stmt.response.len()))?;
    e.check(&stmt).map_err(|w| rf(NAME_EXPECT, format!("expectation: {w}")))?;
    if has_backward_operands {
        let active = crate::skel::v4drv::with(|v| {
            v.require_b3_forward_operands(has_b2_silu_prime)?;
            if has_gnf_a17 {
                v.require_gnf_a17()?;
            }
            if has_x0_frac {
                v.require_x0_frac(stmt.x0_frac, stmt.w_unemb_frac)?;
            }
            Ok(true)
        });
        need(active == Some(true), NAME_LAYERS, || "cannot start the Nano forward operand openings".into())?;
    }
    let has_wgrads = wgrads.is_some();
    let staged_br14 = if let Some(payload) = wgrads {
        let br14_root = crate::skel::v4drv::with(|v| Ok(v.boundary_record().root))
            .ok_or_else(|| rf(NAME_MAIN, "no installed BR14 record for gradient staging"))?;
        super::m1_bwd_chain::stage_nano_wgrads_with_bridge(
            payload, br14_root, gradient_bridge, has_head_norms.then_some(stmt.w_unemb_frac),
        )
            .map_err(|r| rf(NAME_WGRADS, r.line()))?;
        Some(br14_root)
    } else {
        None
    };
    let t0 = Instant::now();
    let fetch = |i: usize| streamed.layer(i);
    let src = LayerSource::Streamed { n: streamed.len(), fetch: &fetch, probes: streamed.probes() };
    let ok = verify_sound_inference_streamed_sv(&stmt, svr.sb13.as_ref(), &streamed.proof, &src) && crate::skel::sites_drained();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    drop(tmp);
    if !ok {
        let r = crate::skel::v4drv::refusal().map(|r| r.line()).unwrap_or_default();
        return Err(rf(classify(&r), format!("0xB8 verification failed {r}")));
    }
    let wgrad_claims_checked = if has_wgrads {
        let checked = super::m1_bwd_chain::nano_wgrads_checked();
        need(checked == NANO_BR14_WGRAD_CLAIMS, NAME_WGRADS, || {
            format!("composed proof authenticated {checked} of {NANO_BR14_WGRAD_CLAIMS} weight-gradient claims")
        })?;
        checked
    } else {
        0
    };
    let (floor_br14_blocks, scatter_bridge_checked) = super::m1_bwd_chain::nano_gradient_bridge_checked();
    if has_gradient_bridge {
        need(floor_br14_blocks == FLOOR_BLOCKS && scatter_bridge_checked, NAME_GRADIENT_BRIDGE, || {
            format!("composed proof authenticated {floor_br14_blocks}/{FLOOR_BLOCKS} floor blocks and scatter={scatter_bridge_checked}")
        })?;
    }
    if has_head_norms {
        let committed_br14 = staged_br14
            .ok_or_else(|| rf(NAME_GRADIENT_BRIDGE, "missing BR14 root for the dlogits guard"))?;
        let domain_ok = crate::skel::v4drv::with(|v| {
            super::b3_dlogits_a17::verify_committed_dlogits_guard(v, committed_br14)?;
            Ok(true)
        });
        need(domain_ok == Some(true), NAME_GRADIENT_BRIDGE, || "committed dlogits A17 guard domain did not verify".into())?;
    }
    let bwd_line = crate::skel::v4drv::bwd_open_line().ok_or_else(|| rf(NAME_MAIN, "no backward open line"))?;
    let pinned = format!("backward statement pinned ({})", hex(&bwd));
    for want in BWD_LINE_PINS.iter().copied().chain([pinned.as_str()]) {
        need(bwd_line.contains(want), NAME_MAIN, || format!("backward line lacks `{want}`"))?;
    }
    let head_summary = head_b3::summary().ok_or_else(|| rf(NAME_HEAD, "the staged head section did not run to its opening"))?;
    need(head_summary.head_norms_checked == has_head_norms, NAME_HEAD, || "head normalizer openings do not match the archive".into())?;
    need(head_summary.backward_joins_checked == has_joined_backward, NAME_HEAD, || {
        "backward openings do not match the archive".into()
    })?;
    need(head_summary.masked_row_checked == has_masked_row, NAME_HEAD, || {
        "masked loss row opening does not match the archive".into()
    })?;
    let head_line = head_summary.line();
    let layers_line =
        layers_b3::summary().map(|s| s.line()).ok_or_else(|| rf(NAME_LAYERS, "the staged layers section did not run to its openings"))?;
    let tokens = stmt.token_ids.clone().ok_or_else(|| rf(NAME_MAIN, "private prompt: no token ids"))?;
    need(tokens.len() == NANO_SEQ, NAME_MAIN, || format!("the 0xB8 statement has {} token ids, not {NANO_SEQ}", tokens.len()))?;
    let (mr14, br14) = crate::skel::v4drv::with(|v| Ok((v.model_record().root, v.boundary_record().root)))
        .ok_or_else(|| rf(NAME_MAIN, "no MR14 or BR14 record"))?;
    let attention_numerator_heads_checked = crate::skel::v4drv::with(|v| Ok(v.br14_attention_numerators_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no attention numerator opening inventory"))?;
    let expected_attention_heads = if has_attention_numerators { super::b3_attention_numerator::NUMERATOR_HEADS } else { 0 };
    need(attention_numerator_heads_checked == expected_attention_heads, NAME_LAYERS, || {
        format!("authenticated {attention_numerator_heads_checked} attention heads, owed {expected_attention_heads}")
    })?;
    let a17_scale_slices_checked = crate::skel::v4drv::with(|v| Ok(v.br14_a17_scales_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no A17 scale opening inventory"))?;
    let expected_scale_slices = if has_a17_scales { super::b3_dlogits_a17::exact::A17_SLICES } else { 0 };
    need(a17_scale_slices_checked == expected_scale_slices, NAME_GRADIENT_BRIDGE, || {
        format!("authenticated {a17_scale_slices_checked} exact dlogits scale slices, owed {expected_scale_slices}")
    })?;
    let layer_row_scales_checked = crate::skel::v4drv::with(|v| Ok(v.br14_layer_row_scales_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no layer row scale inventory"))?;
    let expected_row_scales = if has_a17_scales { super::b3_layer_row_scale::ROW_SCALE_VALUES } else { 0 };
    need(layer_row_scales_checked == expected_row_scales, NAME_LAYERS, || {
        format!("authenticated {layer_row_scales_checked} layer row scales, owed {expected_row_scales}")
    })?;
    let loss_numerators_checked = super::b3_ce_numerators::scope::checked();
    need(loss_numerators_checked == has_loss_numerators, NAME_HEAD, || {
        "loss numerator proof did not run against the verified forward logits".into()
    })?;
    let mlp_up_layers_checked = crate::skel::v4drv::with(|v| Ok(v.br14_mlp_up_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no MLP Up opening inventory"))?;
    let expected_mlp_up = if has_mlp_up { super::b3_mlp_up::UP_VALUES } else { 0 };
    need(mlp_up_layers_checked == expected_mlp_up, NAME_LAYERS, || {
        format!("authenticated {mlp_up_layers_checked} MLP Up layers, owed {expected_mlp_up}")
    })?;
    let forward_operands_checked = crate::skel::v4drv::with(|v| Ok(v.b3_forward_operands_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no forward operand opening inventory"))?;
    let expected_forward_operands = if has_backward_operands { NANO_FORWARD_OPERANDS } else { 0 };
    need(forward_operands_checked == expected_forward_operands, NAME_LAYERS, || {
        format!("authenticated {forward_operands_checked} forward operands, owed {expected_forward_operands}")
    })?;
    let b2_silu_prime_checked = crate::skel::v4drv::with(|v| Ok(v.b2_silu_prime_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no B.2 SiLU derivative opening inventory"))?;
    let expected_derivatives = if has_b2_silu_prime { f8::N_LAYERS } else { 0 };
    need(b2_silu_prime_checked == expected_derivatives, NAME_LAYERS, || {
        format!("authenticated {b2_silu_prime_checked} B.2 SiLU derivative layers, owed {expected_derivatives}")
    })?;
    let gnf_a17_checked = crate::skel::v4drv::with(|v| Ok(v.gnf_a17_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no exact GNF A17 opening inventory"))?;
    let expected_gnf_a17 = if has_gnf_a17 { 2 } else { 0 };
    need(gnf_a17_checked == expected_gnf_a17, NAME_GRADIENT_BRIDGE, || {
        format!("authenticated {gnf_a17_checked} GNF A17 claims, owed {expected_gnf_a17}")
    })?;
    let x0_frac_checked = crate::skel::v4drv::with(|v| Ok(v.x0_frac_opened()))
        .ok_or_else(|| rf(NAME_MAIN, "no embedding fraction opening inventory"))?;
    need(x0_frac_checked == usize::from(has_x0_frac), NAME_GRADIENT_BRIDGE, || {
        format!("authenticated {x0_frac_checked} embedding fraction claims, owed {}", usize::from(has_x0_frac))
    })?;
    // For the operand archive, successful main verification has completed
    // all dgrad reductions and their mandatory proof-end model claims.
    let dgrad_gemms_checked = if has_backward_operands { NANO_DGRADS } else { 0 };
    let dgrad_model_claims_checked = if has_backward_operands { NANO_DGRAD_MODEL_CLAIMS } else { 0 };
    let leaves: Vec<LeafFracs> = stmt.layers.iter().map(|l| l.leaves.clone()).collect();
    Ok(B8Facts {
        batch: batch_digest(&tokens),
        mr14,
        br14,
        design: design.0,
        fwd: fwd_stmt_digest(&stmt),
        bwd,
        leaves,
        w_unemb_frac: stmt.w_unemb_frac,
        stmt_version: svr.stmt_version,
        pins,
        bwd_stmt,
        bwd_line,
        head_line,
        layers_line,
        wgrad_claims_checked,
        floor_br14_blocks,
        scatter_bridge_checked,
        attention_numerator_heads_checked,
        a17_scale_slices_checked,
        layer_row_scales_checked,
        loss_numerators_checked,
        mlp_up_layers_checked,
        forward_operands_checked,
        b2_silu_prime_checked,
        gnf_a17_checked,
        x0_frac_checked,
        masked_row_checked: head_summary.masked_row_checked,
        // C derives every grid before the layer joins. All 112 claims must
        // have opened successfully above to reach this point.
        operand_grids_checked: if has_masked_row { super::b3_forward_operands::GRID_COUNT } else { 0 },
        dgrad_gemms_checked,
        dgrad_model_claims_checked,
        ms,
    })
}

// ---- The optimizer proof (supplied by the caller)

/// What the verified optimizer proof fixes.
#[derive(Clone, Debug)]
pub struct Opt19Facts {
    pub or14_in: [u8; 32],
    pub or14_out: [u8; 32],
    /// The `MR14_in` root its `O_end` opened.
    pub mr14: [u8; 32],
    /// The `BR14` root its `O_end` opened.
    pub br14: [u8; 32],
    /// Nine only after the optimizer checked its FLOOR blocks against BR14.
    pub floor_br14_blocks: usize,
    pub pub_st: PubSt,
    /// The recipe words (lr, wd, beta1, beta2, eps) its pinned hyper words come from.
    pub recipe_bits: [u32; 5],
    /// The AdamW step its header and statement carry.
    pub step_t: u32,
    /// The 8 AdamW words its kc2 statement binds (`adam_hyper(step_t)`).
    pub hyper_bits: [u32; 8],
    /// The clip words (max_norm, clip_eps) of its chunk-0 clip gate.
    pub clip_bits: [u32; 2],
    pub line: String,
    pub ms: f64,
}

/// Full verification of an optimizer proof against its `OR14_in` pin and the
/// statement's step index (the AdamW step it must carry).
pub type Opt19Verify<'a> = &'a dyn Fn(&[u8], &[u8; 32], u32) -> Result<Opt19Facts, String>;

// ---- The step

/// The fields of the verified `0xB8` side the cross-binding reads.
#[derive(Clone, Debug)]
pub struct B8Bind {
    pub batch: [u8; 32],
    pub mr14: [u8; 32],
    pub br14: [u8; 32],
    pub design: u8,
    pub fwd: [u8; 32],
    pub bwd: [u8; 32],
    pub leaves: Vec<LeafFracs>,
    pub w_unemb_frac: u32,
    pub stmt_version: u8,
}

impl From<&B8Facts> for B8Bind {
    fn from(b: &B8Facts) -> Self {
        B8Bind {
            batch: b.batch,
            mr14: b.mr14,
            br14: b.br14,
            design: b.design,
            fwd: b.fwd,
            bwd: b.bwd,
            leaves: b.leaves.clone(),
            w_unemb_frac: b.w_unemb_frac,
            stmt_version: b.stmt_version,
        }
    }
}

/// The cross-checks an `0xF9` step owes (an `0xF8` step 1 fewer); printed.
pub const CROSS_CHECKS: usize = 16;

#[cfg(test)]
thread_local! {
    static SKIP_SITE: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Off only for the named site under a test's paired mutant.
fn site_on(name: &'static str) -> bool {
    #[cfg(test)]
    return SKIP_SITE.with(|c| c.get()) != Some(name);
    #[cfg(not(test))]
    {
        let _ = name;
        true
    }
}

/// `0xF9` steps run on `0xB9` proofs and `0xF8` steps on `0xB8` proofs.
fn design_pair_ok(step: u8, chain: u8) -> bool {
    is_m1_step_design(step) && is_m1_chain_design(chain) && is_declared_weight_fracs_design(step) == is_declared_weight_fracs_design(chain)
}

/// The statement against both verified proofs.
pub fn cross_bind(s: &F8StepStatement, b: &B8Bind, o: &Opt19Facts) -> StepRes<usize> {
    need(s.fwd_stmt_digest == b.fwd, NAME_FWD, || "statement fwd_stmt_digest differs from the verified 0xB8 forward".into())?;
    need(s.bwd_stmt_digest == b.bwd, NAME_BWD, || "statement bwd_stmt_digest differs from the verifier-derived backward".into())?;
    need(s.batch_digest == b.batch, NAME_BATCH, || "statement batch digest differs from the 0xB8 token ids".into())?;
    need(s.stmt_version == b.stmt_version, NAME_STMT_TIE, || {
        format!("statement byte {:#04x} differs from the 0xB8 statement's {:#04x}", s.stmt_version, b.stmt_version)
    })?;
    need(s.or14_in_root == o.or14_in, NAME_OR14_IN, || "statement OR14_in differs from the verified optimizer's".into())?;
    need(s.or14_out_root == o.or14_out, NAME_OR14_OUT, || "statement OR14_out differs from the verified optimizer's".into())?;
    need(s.mr14_in_root == o.mr14, NAME_MR14_IN, || "statement MR14_in differs from the verified optimizer's MR14".into())?;
    need(s.hyper[..5] == o.recipe_bits, NAME_RECIPE, || format!("optimizer recipe words {:08x?} differ from the statement", o.recipe_bits))?;
    need(s.step_index == o.step_t, NAME_STEP_T, || format!("optimizer AdamW step {} differs from step index {}", o.step_t, s.step_index))?;
    need((1..=MAX_STEP_T).contains(&s.step_index), NAME_STEP_T, || format!("step index {} off 1..={MAX_STEP_T}", s.step_index))?;
    let [lr, wd, b1, b2, eps, ..] = s.hyper;
    let hp = fp32_rne_ref::adam_hyper(s.step_index, lr, wd, b1, b2, eps).map_err(|w| rf(NAME_HYPER, w.name()))?;
    let mut want_h = [0u32; 8];
    want_h.copy_from_slice(&hp.words()[..8]);
    need(o.hyper_bits == want_h, NAME_HYPER, || {
        let d = (0..8).find(|&i| o.hyper_bits[i] != want_h[i]);
        format!("optimizer AdamW words differ from adam_hyper(step {}) (first word {d:?})", s.step_index)
    })?;
    need(s.hyper[5..7] == o.clip_bits, NAME_CLIP, || format!("optimizer clip words {:08x?} differ from the statement", o.clip_bits))?;
    let declared = is_declared_weight_fracs_design(s.design) && is_declared_weight_fracs_design(b.design);
    if declared && site_on(NAME_DECLARED_FRACS) {
        declared_fracs_57(b, &o.pub_st)?;
    }
    let want = f8::build_pub_st(&b.leaves, b.w_unemb_frac).map_err(|r| rf(NAME_PUB_ST, format!("forward leaf fracs: {}", r.line())))?;
    need(o.pub_st == want, NAME_PUB_ST, || {
        let d = (0..f8::N_SCALES).find(|&i| o.pub_st.scales[i] != want.scales[i]);
        format!("optimizer PubST differs from build_pub_st(forward leaf fracs) (first scale {d:?})")
    })?;
    if site_on(NAME_DESIGN_PAIR) {
        need(design_pair_ok(s.design, b.design), NAME_DESIGN_PAIR, || {
            format!("step design {:#04x} with 0xB8-side design {:#04x}: 0xf8 pairs with 0xb8 only, 0xf9 with 0xb9 only", s.design, b.design)
        })?;
    }
    if site_on(NAME_MR14_TIE) {
        need(b.mr14 == o.mr14, NAME_MR14_TIE, || "the 0xB8 MR14 record differs from the optimizer's opened MR14_in".into())?;
    }
    if site_on(NAME_BR14_TIE) {
        need(b.br14 == o.br14, NAME_BR14_TIE, || "the 0xB8 BR14 record differs from the optimizer's opened BR14".into())?;
    }
    Ok(CROSS_CHECKS - usize::from(!declared))
}

/// Under `0xF9`/`0xB9`: every forward leaf frac and `w_unemb` equal
/// `9 + s_T` of the optimizer's in-proof A17 PubST, 57 of 57.
fn declared_fracs_57(b: &B8Bind, pub_st: &PubSt) -> StepRes<()> {
    let lf: Vec<LayerLeafFracs> = b
        .leaves
        .iter()
        .map(|l| LayerLeafFracs {
            wq: l.wq.clone(),
            wo: l.wo.clone(),
            wk: l.wk.clone(),
            wv: l.wv.clone(),
            gate: l.gate,
            up: l.up,
            down: l.down,
            silu: 0,
        })
        .collect();
    validate_declared_weight_fracs_57(&lf, b.w_unemb_frac, &pub_st.scales, WeightFracs::Declared)
        .map_err(|e| rf(NAME_DECLARED_FRACS, format!("forward leaf fracs differ from 9 + s_T of the optimizer's A17 PubST: {e:?}")))
}

/// What [`verify_f8_step`] bound.
#[derive(Clone, Debug)]
pub struct F8StepReport {
    pub archive_version: u32,
    pub seal: [u8; 32],
    pub stmt: F8StepStatement,
    pub stmt_digest: [u8; 32],
    pub b8: B8Facts,
    pub opt19: Opt19Facts,
    pub checks: usize,
    pub pins: usize,
    pub start_pinned: bool,
    /// The `H_D` slot of the batch digest, when a dataset root was pinned.
    pub slot_idx: Option<u64>,
    pub ms: f64,
}

/// The pins a step may carry: batch, `OR14_in`, dataset root.
pub const STEP_PINS: usize = 3;

fn slot_word(slot: Option<u64>) -> String {
    slot.map_or_else(|| "unpinned".into(), |j| j.to_string())
}

impl F8StepReport {
    /// The first line (the chain parses `seal=` and `stmt=` from it).
    pub fn line(&self) -> String {
        let s = &self.stmt;
        let line = format!(
            "TV_F8_STEP VERIFIED step={} seal={} stmt={} batch={} or14_in={} or14_out={} mr14_in={} mr14_b9={} fwd={} bwd={} \
             adam_t={} cross_checks={}/{CROSS_CHECKS} pins={}/{STEP_PINS} dataset_slot_idx={} design={:#04x} stmt_byte={:#04x} \
             b8_verify_ms={:.1} opt19_verify_ms={:.1} step_verify_ms={:.1}",
            s.step_index,
            hex(&self.seal),
            hex(&self.stmt_digest),
            hex(&s.batch_digest),
            hex(&s.or14_in_root),
            hex(&s.or14_out_root),
            hex(&s.mr14_in_root),
            hex(&self.b8.mr14),
            hex(&s.fwd_stmt_digest),
            hex(&s.bwd_stmt_digest),
            self.opt19.step_t,
            self.checks,
            self.pins,
            slot_word(self.slot_idx),
            s.design,
            s.stmt_version,
            self.b8.ms,
            self.opt19.ms,
            self.ms,
        );
        if self.archive_version >= GRADIENT_ARCHIVE_VERSION {
            let archive = std::str::from_utf8(wgrad_archive_ident(self.archive_version).0).expect("ASCII archive magic");
            let mut line = format!(
                "{line} archive={archive} b3_wgrad_claims={}/{NANO_BR14_WGRAD_CLAIMS} floor_br14_blocks={}/{FLOOR_BLOCKS} \
                 optimizer_floor_br14_blocks={}/{FLOOR_BLOCKS} scatter_bridge={}/1 h6_handoff=2/2",
                self.b8.wgrad_claims_checked, self.b8.floor_br14_blocks, self.opt19.floor_br14_blocks, u8::from(self.b8.scatter_bridge_checked),
            );
            if self.archive_version >= HEAD_ARCHIVE_VERSION {
                line.push_str(" head_norms=2/2 dlogits_a17_domain=1/1");
            }
            if self.archive_version >= JOINED_ARCHIVE_VERSION {
                line.push_str(" head_tail=2/2 interlayer=7/7 ce_denom_rows=255/255 attention_denom_layers=8/8 vjp_frac_layers=8/8");
            }
            if self.archive_version >= EXTENDED_ARCHIVE_VERSION {
                let heads = super::b3_attention_numerator::NUMERATOR_HEADS;
                line.push_str(&format!(" attention_numerator_heads={}/{heads}", self.b8.attention_numerator_heads_checked));
                let slices = super::b3_dlogits_a17::exact::A17_SLICES;
                line.push_str(&format!(" dlogits_a17_scale_slices={}/{slices}", self.b8.a17_scale_slices_checked));
                let scales = super::b3_layer_row_scale::ROW_SCALE_VALUES;
                line.push_str(&format!(" layer_row_scales={}/{scales}", self.b8.layer_row_scales_checked));
                let layers = super::b3_mlp_up::UP_VALUES;
                line.push_str(&format!(" mlp_up_layers={}/{layers}", self.b8.mlp_up_layers_checked));
                line.push_str(" attention_prob_transposes=8/8");
                if self.b8.loss_numerators_checked {
                    line.push_str(" loss_numerator_rows=255/255");
                }
            }
            if self.archive_version >= OPERAND_ARCHIVE_VERSION {
                line.push_str(&format!(
                    " b3_forward_operands={}/{NANO_FORWARD_OPERANDS} b3_dgrad_gemms={}/{NANO_DGRADS} b3_dgrad_model_claims={}/{NANO_DGRAD_MODEL_CLAIMS}",
                    self.b8.forward_operands_checked, self.b8.dgrad_gemms_checked, self.b8.dgrad_model_claims_checked,
                ));
            }
            if self.archive_version >= B2_SILU_ARCHIVE_VERSION {
                line.push_str(&format!(" b2_silu_prime_layers={}/{}", self.b8.b2_silu_prime_checked, f8::N_LAYERS));
            }
            if self.archive_version >= GNF_A17_ARCHIVE_VERSION {
                line.push_str(&format!(" gnf_a17_openings={}/2", self.b8.gnf_a17_checked));
            }
            if self.archive_version >= X0_FRAC_ARCHIVE_VERSION {
                line.push_str(&format!(" x0_frac_openings={}/1", self.b8.x0_frac_checked));
            }
            if self.archive_version >= MASKED_ROW_ARCHIVE_VERSION {
                line.push_str(&format!(" masked_loss_row={}/1 operand_grids={}/{}",
                    u8::from(self.b8.masked_row_checked), self.b8.operand_grids_checked, super::b3_forward_operands::GRID_COUNT));
            }
            line
        } else if self.archive_version == WGRAD_ARCHIVE_VERSION {
            format!("{line} archive=TVF8STP3 b3_wgrad_claims={}/{NANO_BR14_WGRAD_CLAIMS}", self.b8.wgrad_claims_checked)
        } else {
            line
        }
    }

    /// The detail lines of both proofs.
    pub fn detail(&self) -> String {
        let detail = format!(
            "TV_F8_STEP_PINS {} | bwd statement (verifier-derived): {}\nTV_F8_STEP_0XB8 {}\n{}\n{}\nTV_F8_STEP_OPT19 {}",
            self.b8.pins, self.b8.bwd_stmt, self.b8.bwd_line, self.b8.head_line, self.b8.layers_line, self.opt19.line
        );
        if self.archive_version == WGRAD_ARCHIVE_VERSION {
            format!("{detail}\nTV_F8_STEP_WGRAD canonical_rows=57 claims={}/{NANO_BR14_WGRAD_CLAIMS}; producer FLOOR and embedding scatter remain open", self.b8.wgrad_claims_checked)
        } else {
            detail
        }
    }
}

/// 1 archive: codec and seal, statement pins, the `H_D` opening, both
/// proofs, cross-binding.
pub fn verify_f8_step(
    bytes: &[u8],
    expected_batch: Option<[u8; 32]>,
    expected_or14_in: Option<[u8; 32]>,
    expected_dataset_root: Option<[u8; 32]>,
    opt19: Opt19Verify<'_>,
) -> StepRes<F8StepReport> {
    verify_f8_step_inner(bytes, expected_batch, expected_or14_in, expected_dataset_root, opt19,
        |a, wgrads, bridge| verify_b8_parts_with_gradient_bridge(&a.expect, &a.main_0xb8, &a.head_b3, &a.layers_b3, wgrads, bridge))
}

// Keep the two subproof verifiers behind the same private composition boundary.
// Only tests in this module supply synthetic model facts. The public entry point
// above always authenticates the model proof and every required extension.
fn verify_f8_step_inner(
    bytes: &[u8],
    expected_batch: Option<[u8; 32]>,
    expected_or14_in: Option<[u8; 32]>,
    expected_dataset_root: Option<[u8; 32]>,
    opt19: Opt19Verify<'_>,
    model: impl FnOnce(&F8StepArchive, Option<B3WgradPayload>, Option<GradientBridgePayload>) -> StepRes<B8Facts>,
) -> StepRes<F8StepReport> {
    let t0 = Instant::now();
    let (a, wgrads, gradient_bridge, seal) = decode_step_archive_with_gradient_bridge(bytes)?;
    let archive_version = archive_version(wgrads.is_some(), gradient_bridge.as_ref());
    let s = F8StepStatement::decode(&a.stmt).map_err(F8StepRefusal::from)?;
    check_statement(&s, F8Mode::of_build())?;
    need(archive_version < X0_FRAC_ARCHIVE_VERSION || is_declared_weight_fracs_design(s.design), NAME_DECLARED_FRACS, || {
        "the embedding fraction proof needs the declared step design and its verified optimizer fraction".into()
    })?;
    let mut pins = 0;
    if let Some(b) = expected_batch {
        need(s.batch_digest == b, NAME_BATCH_PIN, || "statement batch digest differs from the expected batch".into())?;
        pins += 1;
    }
    if let Some(r) = expected_or14_in {
        need(s.or14_in_root == r, NAME_OR14_PIN, || "statement OR14_in differs from the expected OR14_in".into())?;
        pins += 1;
    }
    let slot_idx = match expected_dataset_root {
        Some(root) => {
            pins += 1;
            Some(verify_dataset_part(&a.dataset, &s, &root)?)
        }
        None => None,
    };
    let b8 = model(&a, wgrads, gradient_bridge)?;
    let o = opt19(&a.opt19, &s.or14_in_root, s.step_index).map_err(|w| rf(NAME_OPT19, w))?;
    let checks = cross_bind(&s, &B8Bind::from(&b8), &o)?;
    let required_optimizer_blocks = if archive_version >= GRADIENT_ARCHIVE_VERSION { FLOOR_BLOCKS } else { 0 };
    need(o.floor_br14_blocks == required_optimizer_blocks, NAME_GRADIENT_BRIDGE, || {
        format!("optimizer authenticated {} BR14 floor blocks, owed {required_optimizer_blocks}", o.floor_br14_blocks)
    })?;
    let stmt_digest = s.digest();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(F8StepReport { archive_version, seal, stmt: s, stmt_digest, b8, opt19: o, checks, pins, start_pinned: expected_or14_in.is_some(), slot_idx, ms })
}

fn archive_version(wgrads: bool, bridge: Option<&GradientBridgePayload>) -> u32 {
    match (wgrads, bridge) {
        (_, Some(bridge)) if bridge.masked_row() => MASKED_ROW_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.x0_frac().is_some() => X0_FRAC_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.gnf_a17().is_some() => GNF_A17_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.b2_silu_prime().is_some() => B2_SILU_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.dgrad().is_some() => OPERAND_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.loss_numerators().is_some() => EXTENDED_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.head_norms.as_ref().is_some_and(|h| h.joined.is_some()) => JOINED_ARCHIVE_VERSION,
        (_, Some(bridge)) if bridge.head_norms.is_some() => HEAD_ARCHIVE_VERSION,
        (_, Some(_)) => GRADIENT_ARCHIVE_VERSION,
        (true, None) => WGRAD_ARCHIVE_VERSION,
        (false, None) => ARCHIVE_VERSION,
    }
}

// ---- The open conditions and the claim

pub const CLAIM: &str = "closed weights, masked, conditions open";

const F8_LEGACY_GRADIENT_OPEN: &str =
    "B3-BR14 gradient tie remains open: opt19 authenticates its inputs against the BR14 B3 gradient region and \
     checks COL_EG from the supplied FLOOR blocks. The composed step authenticates 0 of 342 closing claims from \
     the 57 B3 wgrad GEMM units. The backward producers must also authenticate the FLOOR blocks and the tied \
     embedding scatter leg before the optimizer update is bound to the backward computation";

const F8_LEGACY_LAYERS_OPEN: &str =
    "B3-L layers section: its 8 named conditions (the layer witness is the step's CPU B3 trace staged on the host; the \
     inter-layer, forward and head consumption ties await B3-JOIN)";
const F8_LAYERS_OPEN: &str =
    "B3-L layers section: the layer witness is the step's CPU B3 trace staged on the host; other inter-layer and forward ties remain open";
const F8_LAYERS_JOINED: &str =
    "B3-L layers section: the layer witness is the step's CPU B3 trace staged on the host; forward operand ties including attention numerators remain open";
const F8_LAYERS_ATTENTION_JOINED: &str =
    "B3-L layers section: the layer witness is the step's CPU B3 trace staged on the host; other forward operand ties remain open";

const F8_LAYERS_OPERANDS_JOINED: &str =
    "B3-L layers section: the backward trace is staged on the host. \
     Legacy replay takes five public backward operand grids from the proof and does not bind the final masked loss row";
const F8_LAYERS_BOUND_GRIDS: &str = "B3-L layers section: the backward trace is staged on the host";

const F8_LEGACY_HEAD_OPEN: &str =
    "B3-H head section: its 6 named conditions (the HN1 and HN2 inputs are not tied to their upstream matmuls; the H6 \
     CastGrid of the head oracle is not tied to layer 0 O1 e_blk: HeadH6GridTie is not wired into the step)";
const F8_HEAD_OPEN: &str =
    "B3-H head section: HN1 and HN2 inputs are not tied to their upstream matmuls; the other head conditions remain open";
const F8_HEAD_NORMS_JOINED: &str =
    "B3-H head section: other head conditions remain open, including cross-entropy and B.2 consumption connections";
const F8_HEAD_LOSS_JOINED: &str =
    "B3-H head section: other B.2 consumption connections remain open";
const F8_B2_LEGACY_OPEN: &str =
    "0xB8 backward: its 7 named conditions (forward C1b clear parts, d_rows and public D_pub, ce_probs untied, SiLU' not LogUp-bound, \
     A17 off on the exact-field backward, twin-rule author, auditor pins, step scope)";
const F8_B2_SILU_JOINED: &str =
    "0xB8 backward: forward C1b clear parts, d_rows and public D_pub, remaining exact-field A17 guard coverage, \
     twin-rule author, auditor pins, and step scope";
const F8_B2_A17_JOINED: &str =
    "0xB8 backward: forward C1b clear parts, d_rows and public D_pub, twin-rule author, auditor pins, and step scope";
const F8_A17_OPEN: &str =
    "backward and activation A17 scale rule enforced by the prover alone (TV-C04; weight A17 [-9, 126] proved in-proof by opt19 on 0xf9)";
const F8_X0_FRAC_OPEN: &str =
    "the first-layer embedding fraction x0_frac is pinned by the inner expectation; deriving it from the authenticated BF16 embedding rows remains open";

/// Open conditions of 1 verified step, whatever its pins.
pub const F8_STEP_OPEN: [&str; 12] = [
    "DEV statement byte 0xf4: no record statement byte admits design 0xf8 or 0xf9, so a record build refuses every step",
    F8_LEGACY_LAYERS_OPEN,
    F8_LEGACY_HEAD_OPEN,
    F8_B2_LEGACY_OPEN,
    F8_LEGACY_GRADIENT_OPEN,
    "MR14 and BR14 are 1 commitment each per step, opened by 2 proofs (the 0xB8 side's O_end and the optimizer's) under 1 \
     seed: the H1-ZK-E 2-opening amendment, the 2-opening simulator and the pad accounting are open (TV-C11)",
    "PubST scale alignment, 0xf8 steps only: optimizer PubST = build_pub_st(verified forward leaf fracs), but the 0xB8 \
     forward gives LeafFracs - 9 on a data-dependent grid (the trailing zeros of each tensor's codes), not the explicit A17 \
     s_T, so a tensor with no odd subnormal code moves its PubST (0xf9 steps: DeclaredFracs57 checks 9 + s_T, 57 of 57)",
    F8_A17_OPEN,
    "optimizer: OC6 GPU atomic multiplicities, masks drawn on the host, 19 per-chunk C2' openings",
    "secret weights leave the device: D2H codes and masters in scrubbed host buffers for the in-process 0xB8 side's model \
     and the host twin of the B3 gradients and floors (no secret file)",
    "D32 DEV cuts: S 256 tokens per step (PLAN 8,192), the 17 RMSNorm gains frozen at 1.0, tensor-wide weight scales in \
     [-9, 126] (D12: tile scales in [-126, 126]); the RoPE tables on the FP8 grid (Fp8Cr), not the Q14 grid of K1-8",
    "TV-C01 query word: the version-4 header query word (342) is not reconciled with the settled C2' counts (t0 189, \
     tt 155, 654 at rate 1/8 round 3, 809 at round 4)",
];

/// Open when no dataset root is pinned (`--expect-dataset-root`).
pub const F8_OPEN_NO_HD: &str =
    "the batch digests are not opened against a registered dataset root H_D (TV-C12): no dataset root pinned";

/// The open conditions of 1 step: [`F8_STEP_OPEN`], plus [`F8_OPEN_NO_HD`]
/// when the batch digest was not opened against a pinned `H_D`.
pub fn step_open(dataset_pinned: bool) -> Vec<&'static str> {
    let mut v = F8_STEP_OPEN.to_vec();
    if !dataset_pinned {
        v.push(F8_OPEN_NO_HD);
    }
    v
}

/// Version 3 authenticates GEMM closings only; the other gradient-producing
/// obligations must remain visible rather than being renamed as closed.
pub const F8_WGRAD_REMAINING: &str =
    "B3-BR14 version-3 gradient boundary: the 57 wgrad GEMMs have their 342 closing claims authenticated by the composed main proof. \
     Producer FLOOR blocks and the tied embedding scatter leg remain open, so the optimizer update is not yet fully bound to the backward computation";

fn close_gradient_conditions(open: &mut Vec<&'static str>, head_norms: bool, backward_joined: bool) {
    open.retain(|condition| *condition != F8_LEGACY_GRADIENT_OPEN);
    for condition in open {
        if *condition == F8_LEGACY_HEAD_OPEN {
            *condition = if head_norms { F8_HEAD_NORMS_JOINED } else { F8_HEAD_OPEN };
        } else if *condition == F8_LEGACY_LAYERS_OPEN {
            *condition = if backward_joined { F8_LAYERS_JOINED } else { F8_LAYERS_OPEN };
        }
    }
}

const F8_OPEN_NO_START: &str = "no external starting checkpoint supplied (--expect-or14-in). The optimizer uses the archive's own incoming root";

fn report_open(report: &F8StepReport) -> Vec<&'static str> {
    let mut open = step_open_with_wgrads(report.slot_idx.is_some(), report.archive_version, report.b8.wgrad_claims_checked);
    if !report.start_pinned {
        open.push(F8_OPEN_NO_START);
    }
    if report.checked_gradient_bridge() {
        close_gradient_conditions(&mut open, report.archive_version >= HEAD_ARCHIVE_VERSION, report.archive_version >= JOINED_ARCHIVE_VERSION);
        if report.archive_version >= EXTENDED_ARCHIVE_VERSION {
            close_attention_condition(&mut open);
            close_loss_condition(&mut open);
        }
        if report.archive_version >= OPERAND_ARCHIVE_VERSION {
            close_operand_condition(&mut open);
            if report.archive_version >= MASKED_ROW_ARCHIVE_VERSION && report.b8.masked_row_checked
                && report.b8.operand_grids_checked == super::b3_forward_operands::GRID_COUNT
            {
                close_masked_row_condition(&mut open);
            }
        }
        if report.archive_version >= B2_SILU_ARCHIVE_VERSION {
            close_b2_silu_condition(&mut open);
        }
        if report.archive_version >= GNF_A17_ARCHIVE_VERSION && report.b8.gnf_a17_checked == 2 {
            close_gnf_a17_condition(&mut open);
        }
        if report.archive_version >= X0_FRAC_ARCHIVE_VERSION && report.b8.x0_frac_checked == 1 {
            open.retain(|condition| *condition != F8_X0_FRAC_OPEN);
        }
    }
    open
}

fn close_attention_condition(open: &mut [&'static str]) {
    if let Some(condition) = open.iter_mut().find(|condition| **condition == F8_LAYERS_JOINED) {
        *condition = F8_LAYERS_ATTENTION_JOINED;
    }
}

fn close_operand_condition(open: &mut [&'static str]) {
    if let Some(condition) = open.iter_mut().find(|condition| **condition == F8_LAYERS_ATTENTION_JOINED) {
        *condition = F8_LAYERS_OPERANDS_JOINED;
    }
}

fn close_masked_row_condition(open: &mut [&'static str]) {
    if let Some(condition) = open.iter_mut().find(|condition| **condition == F8_LAYERS_OPERANDS_JOINED) {
        *condition = F8_LAYERS_BOUND_GRIDS;
    }
}

fn close_loss_condition(open: &mut [&'static str]) {
    if let Some(condition) = open.iter_mut().find(|condition| **condition == F8_HEAD_NORMS_JOINED) {
        *condition = F8_HEAD_LOSS_JOINED;
    }
}

fn close_b2_silu_condition(open: &mut [&'static str]) {
    if let Some(condition) = open.iter_mut().find(|condition| **condition == F8_B2_LEGACY_OPEN) {
        *condition = F8_B2_SILU_JOINED;
    }
}

fn close_gnf_a17_condition(open: &mut [&'static str]) {
    for condition in open {
        if *condition == F8_B2_SILU_JOINED {
            *condition = F8_B2_A17_JOINED;
        } else if *condition == F8_A17_OPEN {
            *condition = F8_X0_FRAC_OPEN;
        }
    }
}

fn step_open_with_wgrads(dataset_pinned: bool, archive_version: u32, checked: usize) -> Vec<&'static str> {
    let mut open = step_open(dataset_pinned);
    if archive_version == WGRAD_ARCHIVE_VERSION && checked == NANO_BR14_WGRAD_CLAIMS
    {
        for condition in &mut open {
            if *condition == F8_LEGACY_GRADIENT_OPEN {
                *condition = F8_WGRAD_REMAINING;
            }
        }
    }
    open
}

/// Open conditions the chain adds.
pub const F8_CHAIN_OPEN: [&str; 1] =
    ["OR14_out(1) = OR14_in(2) is opened by 2 proofs: the 2-step simulator and the 2-opening accounting are open (TV-C11)"];

/// What the step verifier closes that the parts alone leave open.
pub const F8_CLOSED: &str = "closed by the step verifier: forward and backward statement digests re-derived from the verified \
0xB8, batch digest = the verified 0xB8 token ids, OR14_in, OR14_out and MR14_in = the verified optimizer roots, the \
optimizer's AdamW step = the statement's step index with its 8 hyper words recomputed by adam_hyper and its 2 clip words = \
the statement's, the batch digest opened at 1 slot of H_D when a root is pinned, the 0xB8 side's MR14 and BR14 roots = the optimizer's \
opened roots, and on 0xf9 every forward leaf frac and w_unemb = 9 + s_T of the optimizer's in-proof A17 PubST (57 of 57); \
the optimizer proves GainFrozen (N = 0, w = 1.0, \
m = v = 0) on the 4,352 chunk-18 gain rows and zero padding rows; the optimizer header's c1 to c7 stay set as its \
verifier owes, c1, c4 and c7 restated by the B3-BR14 gradient tie item for this real-weights run";

fn closed_summary(gradient_bridge_checked: bool) -> std::borrow::Cow<'static, str> {
    if gradient_bridge_checked {
        let (base, _) = F8_CLOSED.split_once("; the optimizer header").expect("legacy disclosure");
        format!("{base}; the 342 GEMM claims, 9 FLOOR blocks and embedding scatter are authenticated against the shared BR14 root, with both layer-0 inputs of H6 bound to the backward normalizer").into()
    } else {
        F8_CLOSED.into()
    }
}

impl F8StepReport {
    fn checked_gradient_bridge(&self) -> bool {
        self.archive_version >= GRADIENT_ARCHIVE_VERSION
            && self.b8.wgrad_claims_checked == NANO_BR14_WGRAD_CLAIMS
            && self.b8.floor_br14_blocks == FLOOR_BLOCKS
            && self.opt19.floor_br14_blocks == FLOOR_BLOCKS
            && self.b8.scatter_bridge_checked
    }
}

fn listing(items: &[&str]) -> String {
    items.iter().enumerate().map(|(i, c)| format!("{} {c}", i + 1)).collect::<Vec<_>>().join("; ")
}

fn dev_tag(ver: u8) -> String {
    if is_part_f(ver) { format!(" [DEV {ver:#04x}, not of record]") } else { String::new() }
}

/// The banner of 1 verified step.
pub fn step_banner(r: &F8StepReport) -> String {
    let tag = dev_tag(r.stmt.stmt_version);
    let open = report_open(r);
    let closed = closed_summary(r.checked_gradient_bridge());
    format!(
        "TV_F8_STEP_BANNER{tag} step={} proofs_opened=1/1 | claim: {CLAIM} ({}){tag} | {closed} | open: {}",
        r.stmt.step_index,
        open.len(),
        listing(&open)
    )
}

/// G-RECIPE-DIFF: the pinned step recipe against the PLAN section 5
/// constants, 1 machine line; `design` is the verified step's, if any.
pub fn recipe_diff_line(design: Option<u8>) -> String {
    recipe_diff_with_gradient_status(design, &format!("b3_br14_opt19_only:OPEN(0/{NANO_BR14_WGRAD_CLAIMS}_Br14TieUnits)"))
}

/// Use the gradient status of the actual archive, after verifying its openings.
pub fn verified_recipe_diff_line(report: &F8StepReport) -> String {
    if report.checked_gradient_bridge() {
        recipe_diff_with_gradient_status(
            Some(report.stmt.design),
            &format!("b3_br14_gemm:CHECKED({NANO_BR14_WGRAD_CLAIMS}/{NANO_BR14_WGRAD_CLAIMS}),floor:CHECKED({FLOOR_BLOCKS}/{FLOOR_BLOCKS}),scatter:CHECKED(1/1),h6_handoff:CHECKED(2/2)"),
        )
    } else if report.archive_version == WGRAD_ARCHIVE_VERSION && report.b8.wgrad_claims_checked == NANO_BR14_WGRAD_CLAIMS {
        recipe_diff_with_gradient_status(
            Some(report.stmt.design),
            &format!("b3_br14_gemm:CHECKED({NANO_BR14_WGRAD_CLAIMS}/{NANO_BR14_WGRAD_CLAIMS}),floor_scatter:OPEN"),
        )
    } else {
        recipe_diff_line(Some(report.stmt.design))
    }
}

fn recipe_diff_with_gradient_status(design: Option<u8>, gradient_status: &str) -> String {
    let plan: [(&str, &str, f32); 7] = [
        ("lr", "6e-4", 6e-4),
        ("wd", "0.1", 0.1),
        ("beta1", "0.9", 0.9),
        ("beta2", "0.95", 0.95),
        ("eps", "1e-8", 1e-8),
        ("max_norm", "1.0", 1.0),
        ("clip_eps", "1e-6", 1e-6),
    ];
    let word = |ok: bool| if ok { "MATCH" } else { "DIFF" };
    let mut v: Vec<String> = plan.iter().zip(f8::NANO_HYPER).map(|(&(k, x, f), w)| format!("{k}={x}:{}", word(w == f.to_bits()))).collect();
    let sh = f8::NANO_SHAPE;
    v.push(format!("seq={}:{}", sh.seq, word(sh.seq == 256)));
    v.push(format!("batch_seqs={}:RULED_DEV_CUT_D32(plan_32)", sh.batch_seqs));
    v.push("step_t=dynamic:MATCH".into());
    v.push("gains=frozen:RULED_DEV_CUT_D32".into());
    v.push("scales=tensor_wide:RULED_DEV_CUT_D32".into());
    v.push(match design {
        Some(d) if is_declared_weight_fracs_design(d) => format!("weight_fracs=declared_9+s_T({d:#04x}):MATCH"),
        Some(d) => format!("weight_fracs=tightened({d:#04x}):DIFF"),
        None => "weight_fracs=per_step".into(),
    });
    v.push(format!("grads={gradient_status}"));
    v.push("rope_grid=fp8_cr:DIFF(K1-8_Q14)".into());
    v.push(format!("a17_s_T=[{DECLARED_SCALE_MIN},{DECLARED_SCALE_MAX}]:DIFF(D12_clamp_[-126,126])"));
    format!("TV_F8_RECIPE_DIFF recipe_diff_words=({})", v.join(","))
}

/// G-RECIPE-DIFF facts of a verified statement: its 7 hyper words, its
/// tokens per step, and the frozen gains and tensor-wide scales (D32) that
/// the optimizer proves; top-level keys the lint reads.
pub fn recipe_fact_line(hyper: &[u32; 7], shape: &f8::NanoShape) -> String {
    let f = |i: usize| f32::from_bits(hyper[i]);
    let tokens = u32::from(shape.seq) * u32::from(shape.batch_seqs);
    format!(
        "TV_F8_RECIPE recipe=lr{},b{}/{},wd{},eps{},clip{} S={tokens} gains=frozen scales=tensor_wide",
        f(0),
        f(2),
        f(3),
        f(1),
        f(4),
        f(5)
    )
}

// ---- The chain

/// What a step child echoes about the bytes it verified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8StepEcho {
    pub step: u32,
    pub seal: [u8; 32],
    pub stmt_digest: [u8; 32],
    pub line: String,
}

impl F8StepEcho {
    /// Parse the first line of [`F8StepReport::line`].
    pub fn parse(line: &str) -> Option<Self> {
        let rest = line.strip_prefix("TV_F8_STEP VERIFIED ")?;
        let field = |k: &str| rest.split(' ').find_map(|w| w.strip_prefix(k));
        Some(F8StepEcho {
            step: field("step=")?.parse().ok()?,
            seal: hex32(field("seal=")?)?,
            stmt_digest: hex32(field("stmt=")?)?,
            line: line.to_string(),
        })
    }

    fn matches_gradient_receipt(&self, version: u32) -> bool {
        let line = self.line.lines().next().unwrap_or_default();
        let exact = |key: &str, expected: Option<&str>| {
            let mut fields = line.split_whitespace().filter_map(|word| word.strip_prefix(key));
            fields.next() == expected && fields.next().is_none()
        };
        let wgrads = format!("{NANO_BR14_WGRAD_CLAIMS}/{NANO_BR14_WGRAD_CLAIMS}");
        let floors = format!("{FLOOR_BLOCKS}/{FLOOR_BLOCKS}");
        let heads = super::b3_attention_numerator::NUMERATOR_HEADS;
        let attention_heads = format!("{heads}/{heads}");
        let slices = super::b3_dlogits_a17::exact::A17_SLICES;
        let a17_slices = format!("{slices}/{slices}");
        let scales = super::b3_layer_row_scale::ROW_SCALE_VALUES;
        let row_scales = format!("{scales}/{scales}");
        let layers = super::b3_mlp_up::UP_VALUES;
        let mlp_up = format!("{layers}/{layers}");
        let operands = format!("{NANO_FORWARD_OPERANDS}/{NANO_FORWARD_OPERANDS}");
        let dgrads = format!("{NANO_DGRADS}/{NANO_DGRADS}");
        let model_claims = format!("{NANO_DGRAD_MODEL_CLAIMS}/{NANO_DGRAD_MODEL_CLAIMS}");
        let archive = match version {
            ARCHIVE_VERSION => None,
            WGRAD_ARCHIVE_VERSION => Some("TVF8STP3"),
            GRADIENT_ARCHIVE_VERSION => Some("TVF8STP4"),
            HEAD_ARCHIVE_VERSION => Some("TVF8STP5"),
            JOINED_ARCHIVE_VERSION => Some("TVF8STP6"),
            EXTENDED_ARCHIVE_VERSION => Some("TVF8STP7"),
            OPERAND_ARCHIVE_VERSION => Some("TVF8STP8"),
            B2_SILU_ARCHIVE_VERSION => Some("TVF8STP9"),
            GNF_A17_ARCHIVE_VERSION => Some("TVF8STPA"),
            X0_FRAC_ARCHIVE_VERSION => Some("TVF8STPB"),
            MASKED_ROW_ARCHIVE_VERSION => Some("TVF8STPC"),
            _ => return false,
        };
        let has_gradients = version >= GRADIENT_ARCHIVE_VERSION;
        let has_head = version >= HEAD_ARCHIVE_VERSION;
        let has_joined = version >= JOINED_ARCHIVE_VERSION;
        let has_extended = version >= EXTENDED_ARCHIVE_VERSION;
        let has_operands = version >= OPERAND_ARCHIVE_VERSION;
        let has_b2_silu = version >= B2_SILU_ARCHIVE_VERSION;
        let b2_silu = format!("{}/{}", f8::N_LAYERS, f8::N_LAYERS);
        exact("archive=", archive)
            && exact("b3_wgrad_claims=", archive.map(|_| wgrads.as_str()))
            && exact("floor_br14_blocks=", has_gradients.then_some(floors.as_str()))
            && exact("optimizer_floor_br14_blocks=", has_gradients.then_some(floors.as_str()))
            && exact("scatter_bridge=", has_gradients.then_some("1/1"))
            && exact("h6_handoff=", has_gradients.then_some("2/2"))
            && exact("head_norms=", has_head.then_some("2/2"))
            && exact("dlogits_a17_domain=", has_head.then_some("1/1"))
            && exact("head_tail=", has_joined.then_some("2/2"))
            && exact("interlayer=", has_joined.then_some("7/7"))
            && exact("ce_denom_rows=", has_joined.then_some("255/255"))
            && exact("attention_denom_layers=", has_joined.then_some("8/8"))
            && exact("vjp_frac_layers=", has_joined.then_some("8/8"))
            && exact("attention_numerator_heads=", has_extended.then_some(attention_heads.as_str()))
            && exact("dlogits_a17_scale_slices=", has_extended.then_some(a17_slices.as_str()))
            && exact("layer_row_scales=", has_extended.then_some(row_scales.as_str()))
            && exact("mlp_up_layers=", has_extended.then_some(mlp_up.as_str()))
            && exact("attention_prob_transposes=", has_extended.then_some("8/8"))
            && exact("loss_numerator_rows=", has_extended.then_some("255/255"))
            && exact("b3_forward_operands=", has_operands.then_some(operands.as_str()))
            && exact("b3_dgrad_gemms=", has_operands.then_some(dgrads.as_str()))
            && exact("b3_dgrad_model_claims=", has_operands.then_some(model_claims.as_str()))
            && exact("b2_silu_prime_layers=", has_b2_silu.then_some(b2_silu.as_str()))
            && exact("gnf_a17_openings=", (version >= GNF_A17_ARCHIVE_VERSION).then_some("2/2"))
            && exact("x0_frac_openings=", (version >= X0_FRAC_ARCHIVE_VERSION).then_some("1/1"))
            && exact("masked_loss_row=", (version >= MASKED_ROW_ARCHIVE_VERSION).then_some("1/1"))
            && exact("operand_grids=", (version >= MASKED_ROW_ARCHIVE_VERSION).then_some("5/5"))
            && (version < X0_FRAC_ARCHIVE_VERSION || exact("design=", Some("0xf9")))
    }

    /// A complete weight-gradient verdict emitted by the verifier child.
    pub fn checked_nano_wgrads(&self) -> bool {
        self.matches_gradient_receipt(WGRAD_ARCHIVE_VERSION) || self.checked_nano_gradient_bridge()
    }

    pub fn checked_nano_gradient_bridge(&self) -> bool {
        self.matches_gradient_receipt(GRADIENT_ARCHIVE_VERSION) || self.checked_nano_head_bridge()
    }

    pub fn checked_nano_head_bridge(&self) -> bool {
        self.matches_gradient_receipt(HEAD_ARCHIVE_VERSION) || self.checked_nano_backward_joins()
    }

    pub fn checked_nano_backward_joins(&self) -> bool {
        self.matches_gradient_receipt(JOINED_ARCHIVE_VERSION) || self.checked_nano_extended_backward()
    }

    pub fn checked_nano_extended_backward(&self) -> bool {
        self.matches_gradient_receipt(EXTENDED_ARCHIVE_VERSION) || self.checked_nano_backward_operands()
    }

    pub fn checked_nano_backward_operands(&self) -> bool {
        self.matches_gradient_receipt(OPERAND_ARCHIVE_VERSION) || self.checked_nano_b2_silu_prime()
    }

    pub fn checked_nano_b2_silu_prime(&self) -> bool {
        self.matches_gradient_receipt(B2_SILU_ARCHIVE_VERSION) || self.checked_nano_gnf_a17()
    }

    pub fn checked_nano_gnf_a17(&self) -> bool {
        self.matches_gradient_receipt(GNF_A17_ARCHIVE_VERSION) || self.checked_nano_x0_frac()
    }

    pub fn checked_nano_x0_frac(&self) -> bool {
        self.matches_gradient_receipt(X0_FRAC_ARCHIVE_VERSION) || self.checked_nano_masked_row()
    }

    pub fn checked_nano_masked_row(&self) -> bool {
        self.matches_gradient_receipt(MASKED_ROW_ARCHIVE_VERSION)
    }
}

fn all_gradient_bridges_checked(opened: &[F8StepEcho]) -> bool {
    !opened.is_empty() && opened.iter().all(F8StepEcho::checked_nano_gradient_bridge)
}

fn open_for_echoes(dataset_pinned: bool, opened: &[F8StepEcho]) -> Vec<&'static str> {
    if all_gradient_bridges_checked(opened) {
        let mut open = step_open(dataset_pinned);
        close_gradient_conditions(
            &mut open,
            opened.iter().all(F8StepEcho::checked_nano_head_bridge),
            opened.iter().all(F8StepEcho::checked_nano_backward_joins),
        );
        if opened.iter().all(F8StepEcho::checked_nano_extended_backward) {
            close_attention_condition(&mut open);
            close_loss_condition(&mut open);
        }
        if opened.iter().all(F8StepEcho::checked_nano_backward_operands) {
            close_operand_condition(&mut open);
        }
        if opened.iter().all(F8StepEcho::checked_nano_masked_row) {
            close_masked_row_condition(&mut open);
        }
        if opened.iter().all(F8StepEcho::checked_nano_b2_silu_prime) {
            close_b2_silu_condition(&mut open);
        }
        if opened.iter().all(F8StepEcho::checked_nano_gnf_a17) {
            close_gnf_a17_condition(&mut open);
        }
        if opened.iter().all(F8StepEcho::checked_nano_x0_frac) {
            open.retain(|condition| *condition != F8_X0_FRAC_OPEN);
        }
        return open;
    }
    let count = opened.iter().filter(|echo| echo.checked_nano_wgrads()).count();
    if count != 0 && count == opened.len() {
        step_open_with_wgrads(dataset_pinned, WGRAD_ARCHIVE_VERSION, NANO_BR14_WGRAD_CLAIMS)
    } else {
        let mut open = step_open(dataset_pinned);
        if count != 0 {
            open.push(F8_WGRAD_REMAINING);
        }
        open
    }
}

/// Verify step `k` of the exact bytes with its batch and `OR14_in` pins.
pub type StepRunner<'a> = &'a dyn Fn(u32, &[u8], Option<[u8; 32]>, [u8; 32]) -> Result<F8StepEcho, String>;

/// What [`verify_f8_m2_chain`] bound.
#[derive(Clone, Debug)]
pub struct F8ChainReport {
    pub handoff: f8::F8HandoffReport,
    pub start: [u8; 32],
    pub steps: [F8StepEcho; 2],
    pub stmt_version: u8,
    pub batch_pins: usize,
    /// The 2 distinct `H_D` slots, when a dataset root was pinned.
    pub dataset_slots: Option<[u64; 2]>,
    pub ms: f64,
}

/// The `M2` chain: handoff (6/6) and start pin on the exact statement bytes,
/// both batch digests at distinct slots of a pinned `H_D`, then both step
/// proofs through `run` (which pins the same root in each child).
pub fn verify_f8_m2_chain(
    b1: &[u8],
    b2: &[u8],
    start: &[u8; 32],
    batch1: Option<[u8; 32]>,
    batch2: Option<[u8; 32]>,
    dataset_root: Option<[u8; 32]>,
    run: StepRunner<'_>,
) -> StepRes<F8ChainReport> {
    let t0 = Instant::now();
    let tag = |k: u32, r: F8StepRefusal| F8StepRefusal { why: format!("step {k}: {}", r.why), ..r };
    let (a1, wgrad1, bridge1, seal1) = decode_step_archive_with_gradient_bridge(b1).map_err(|r| tag(1, r))?;
    let (a2, wgrad2, bridge2, seal2) = decode_step_archive_with_gradient_bridge(b2).map_err(|r| tag(2, r))?;
    let v1 = archive_version(wgrad1.is_some(), bridge1.as_ref());
    let v2 = archive_version(wgrad2.is_some(), bridge2.as_ref());
    let handoff = f8::verify_m2_f8_handoff_bytes(&a1.stmt, &a2.stmt)?;
    let s1 = F8StepStatement::decode(&a1.stmt)?;
    let s2 = F8StepStatement::decode(&a2.stmt)?;
    need(handoff.steps == (1, 2), NAME_STMT, || format!("M2 is steps 1 then 2, got {} then {}", handoff.steps.0, handoff.steps.1))?;
    f8::check_start_pin(&s1, start)?;
    if let (Some(a), Some(b)) = (batch1, batch2) {
        need(a != b, NAME_BATCH_PIN, || "--expect-batch1 equals --expect-batch2".into())?;
    }
    let mut batch_pins = 0;
    for (k, pin, s) in [(1, batch1, &s1), (2, batch2, &s2)] {
        if let Some(p) = pin {
            need(s.batch_digest == p, NAME_BATCH_PIN, || format!("step {k}: batch digest differs from --expect-batch{k}"))?;
            batch_pins += 1;
        }
    }
    let dataset_slots = match dataset_root {
        Some(root) => {
            let j1 = verify_dataset_part(&a1.dataset, &s1, &root).map_err(|r| tag(1, r))?;
            let j2 = verify_dataset_part(&a2.dataset, &s2, &root).map_err(|r| tag(2, r))?;
            need(j1 != j2, NAME_DATASET_SLOT, || format!("steps 1 and 2 both open H_D slot {j1}"))?;
            Some([j1, j2])
        }
        None => None,
    };
    let mut echoes = Vec::with_capacity(2);
    for (k, b, pin, or_in, seal, s, version) in [
        (1u32, b1, batch1, *start, seal1, &s1, v1),
        (2, b2, batch2, s1.or14_out_root, seal2, &s2, v2),
    ] {
        let e = run(k, b, pin, or_in).map_err(|w| rf(NAME_RUNNER, format!("step {k}: {w}")))?;
        let same = e.step == k && e.seal == seal && e.stmt_digest == s.digest();
        need(same, NAME_ECHO, || format!("step {k}: the child verified other bytes"))?;
        need(e.matches_gradient_receipt(version), NAME_WGRADS, || format!("step {k}: the child gradient verdict differs from the archive version"))?;
        echoes.push(e);
    }
    let e2 = echoes.pop().expect("2");
    let e1 = echoes.pop().expect("2");
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(F8ChainReport { handoff, start: *start, steps: [e1, e2], stmt_version: s1.stmt_version, batch_pins, dataset_slots, ms })
}

impl F8ChainReport {
    pub fn open(&self) -> Vec<&'static str> {
        let mut v = open_for_echoes(self.dataset_slots.is_some(), &self.steps);
        v.extend(F8_CHAIN_OPEN);
        v
    }

    pub fn line(&self) -> String {
        let ds = self.dataset_slots.map_or_else(|| "unpinned".into(), |[a, b]| format!("{a},{b}"));
        format!(
            "TV_M2_F8_VERIFY OK obligations={}/6 or14_link={} steps=1->2 start_pin={} batch_pins={}/2 dataset_slot_idx={ds} stmt1={} \
             stmt2={} seal1={} seal2={} stmt_byte={:#04x} proofs_opened=2/2 chain_verify_ms={:.1}",
            self.handoff.obligations,
            hex(&self.handoff.link_root),
            hex(&self.start),
            self.batch_pins,
            hex(&self.handoff.digests.0),
            hex(&self.handoff.digests.1),
            hex(&self.steps[0].seal),
            hex(&self.steps[1].seal),
            self.stmt_version,
            self.ms,
        )
    }

    pub fn banner(&self) -> String {
        let tag = dev_tag(self.stmt_version);
        let open = self.open();
        let closed = closed_summary(all_gradient_bridges_checked(&self.steps));
        format!(
            "TV_M2_F8_CHAIN VERIFIED{tag} steps=2 proofs_opened=2/2 obligations={}/6 or14_links=1/1 | claim: {CLAIM} ({}), from a \
             committed start{tag} | {closed}; the 6 handoff obligations and the committed start pin on the exact statement bytes | \
             open: {}",
            self.handoff.obligations,
            open.len(),
            listing(&open)
        )
    }
}

// ---- The epoch: N chained steps from 1 committed start

pub const CLASS_EPOCH: &str = "F8Epoch";
pub const NAME_EPOCH_LEN: &str = "EpochLength";
pub const NAME_EPOCH_STMT: &str = "EpochStatement";
pub const NAME_EPOCH_ARCHIVE: &str = "EpochArchive";
pub const NAME_REGISTERED_COVERAGE: &str = "RegisteredCoverage";
pub const NAME_REPEAT: &str = "EpochRepeat";
/// Step files are named `step{t:04}`.
pub const MAX_EPOCH_STEPS: usize = 9999;
/// Optimizer archive format that authenticates the BR14 floor blocks.
pub const OPT19_FLOOR_BR14_MAGIC: &[u8; 9] = b"TVOPT19v5";

fn erf(name: &'static str, why: impl Into<String>) -> F8StepRefusal {
    F8StepRefusal { class: CLASS_EPOCH, name, why: why.into() }
}

fn at(t: u32, r: impl Into<F8StepRefusal>) -> F8StepRefusal {
    let r = r.into();
    F8StepRefusal { why: format!("step {t}: {}", r.why), ..r }
}

/// The archive bytes of step `t` when the run kept it, else `None`.
pub type ArchiveSource<'a> = &'a dyn Fn(u32) -> Result<Option<Vec<u8>>, String>;

/// What [`verify_f8_epoch`] bound.
#[derive(Clone, Debug)]
pub struct F8EpochReport {
    pub steps: u32,
    pub start: [u8; 32],
    pub last_or14_out: [u8; 32],
    pub links: usize,
    pub obligations: usize,
    pub epoch_digest: [u8; 32],
    pub opened: Vec<F8StepEcho>,
    /// Whether every opened batch digest was opened against a pinned `H_D`.
    pub dataset_pinned: bool,
    /// The distinct `H_D` slots of the opened steps, in step order.
    pub slots: Vec<u64>,
    pub stmt_version: u8,
    pub ms: f64,
}

/// Every statement digest in step order, domain-separated.
pub fn epoch_digest(stmts: &[F8StepStatement]) -> [u8; 32] {
    let mut c = chain(b"tv/f8/epoch");
    c.absorb(Tag::new(b"tv/f8/epoch/n"), &(stmts.len() as u64).to_le_bytes());
    for s in stmts {
        c.absorb(Tag::new(b"tv/f8/epoch/stmt"), &s.digest());
    }
    c.digest()
}

/// The 1-based positions of the first value seen twice.
fn first_repeat(xs: &[[u8; 32]]) -> Option<(usize, usize)> {
    let mut seen = std::collections::HashMap::with_capacity(xs.len());
    for (i, x) in xs.iter().enumerate() {
        if let Some(j) = seen.insert(*x, i) {
            return Some((j + 1, i + 1));
        }
    }
    None
}

/// `N` steps on the exact statement bytes: each statement in this build's
/// mode at index `t`, the committed start pin, the 6 handoff obligations on
/// each of the `N - 1` links, then `N` distinct batches, `N + 1` distinct
/// OR14 states and `N` distinct MR14_in roots over the whole chain; then
/// each kept archive (its statement = the step's bytes, its batch digest at
/// a fresh slot of a pinned `H_D`) through `run`.
pub fn verify_f8_epoch(
    stmts: &[Vec<u8>],
    start: &[u8; 32],
    dataset_root: Option<[u8; 32]>,
    archive: ArchiveSource<'_>,
    run: StepRunner<'_>,
) -> StepRes<F8EpochReport> {
    verify_epoch(stmts, start, dataset_root, archive, run, EpochCoverage::HistoricalReplay)
}

/// Verify a registered Nano epoch. The caller checks the registration's
/// statement design, batch digests, and slot schedule against the report.
pub fn verify_registered_f8_epoch(
    stmts: &[Vec<u8>],
    start: &[u8; 32],
    dataset_root: [u8; 32],
    archive: ArchiveSource<'_>,
    run: StepRunner<'_>,
) -> StepRes<F8EpochReport> {
    verify_epoch(stmts, start, Some(dataset_root), archive, run, EpochCoverage::RegisteredNano)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EpochCoverage {
    HistoricalReplay,
    RegisteredNano,
}

fn require_registered_archive(t: u32, version: u32, optimizer: &[u8]) -> StepRes<()> {
    if version != MASKED_ROW_ARCHIVE_VERSION || !optimizer.starts_with(OPT19_FLOOR_BR14_MAGIC) {
        return Err(erf(NAME_REGISTERED_COVERAGE, format!("step {t}: registered verification requires TVF8STPC and TVOPT19v5")));
    }
    Ok(())
}

fn verify_epoch(
    stmts: &[Vec<u8>],
    start: &[u8; 32],
    dataset_root: Option<[u8; 32]>,
    archive: ArchiveSource<'_>,
    run: StepRunner<'_>,
    coverage: EpochCoverage,
) -> StepRes<F8EpochReport> {
    let t0 = Instant::now();
    let n = stmts.len();
    if n == 0 || n > MAX_EPOCH_STEPS {
        return Err(erf(NAME_EPOCH_LEN, format!("{n} steps, owed 1 to {MAX_EPOCH_STEPS}")));
    }
    let mode = F8Mode::of_build();
    let mut ss = Vec::with_capacity(n);
    for (i, b) in stmts.iter().enumerate() {
        let t = i as u32 + 1;
        if b.len() != F8_STMT_LEN {
            return Err(erf(NAME_EPOCH_STMT, format!("step {t}: {} statement bytes, owed {F8_STMT_LEN}", b.len())));
        }
        let s = F8StepStatement::decode(b).map_err(|r| at(t, r))?;
        check_statement(&s, mode).map_err(|r| at(t, r))?;
        if s.step_index != t {
            return Err(erf(f8::NAME_STEP_INDEX, format!("position {t} holds step index {}", s.step_index)));
        }
        ss.push(s);
    }
    f8::check_start_pin(&ss[0], start).map_err(|r| at(1, r))?;
    let mut obligations = 0;
    for t in 1..n {
        let h = f8::verify_m2_f8_handoff_bytes(&stmts[t - 1], &stmts[t])
            .map_err(|r| F8StepRefusal { why: format!("steps {t}->{}: {}", t + 1, r.why), ..F8StepRefusal::from(r) })?;
        let ok = h.steps == (t as u32, t as u32 + 1) && h.link_root == ss[t - 1].or14_out_root && h.obligations == 6;
        if !ok {
            return Err(erf(f8::NAME_OR14_LINK, format!("steps {t}->{}: the handoff bound other steps", t + 1)));
        }
        obligations += h.obligations;
    }
    let batches: Vec<[u8; 32]> = ss.iter().map(|s| s.batch_digest).collect();
    if let Some((a, b)) = first_repeat(&batches) {
        return Err(erf(f8::NAME_BATCH, format!("steps {a} and {b} use 1 batch")));
    }
    let roots: Vec<[u8; 32]> = std::iter::once(ss[0].or14_in_root).chain(ss.iter().map(|s| s.or14_out_root)).collect();
    if let Some((a, b)) = first_repeat(&roots) {
        return Err(erf(NAME_REPEAT, format!("OR14 state {} = OR14 state {}: a cycle (state 0 is the start)", a - 1, b - 1)));
    }
    let mr14: Vec<[u8; 32]> = ss.iter().map(|s| s.mr14_in_root).collect();
    if let Some((a, b)) = first_repeat(&mr14) {
        return Err(erf(NAME_REPEAT, format!("steps {a} and {b} have 1 MR14_in root")));
    }
    let digests: Vec<[u8; 32]> = ss.iter().map(|s| s.digest()).collect();
    let mut opened = Vec::new();
    let (mut slots, mut slot_step) = (Vec::new(), std::collections::HashMap::new());
    for (i, s) in ss.iter().enumerate() {
        let t = i as u32 + 1;
        let Some(bytes) = archive(t).map_err(|w| erf(NAME_EPOCH_ARCHIVE, format!("step {t}: {w}")))? else {
            if coverage == EpochCoverage::RegisteredNano {
                return Err(erf(NAME_EPOCH_ARCHIVE, format!("step {t}: missing registered proof archive")));
            }
            continue;
        };
        let (a, wgrads, bridge, seal) = decode_step_archive_with_gradient_bridge(&bytes).map_err(|r| at(t, r))?;
        let version = archive_version(wgrads.is_some(), bridge.as_ref());
        if coverage == EpochCoverage::RegisteredNano {
            require_registered_archive(t, version, &a.opt19)?;
        }
        if a.stmt != stmts[i] {
            return Err(erf(NAME_EPOCH_ARCHIVE, format!("step {t}: the archive's statement is not step{t:04}.f8stm")));
        }
        if let Some(root) = dataset_root {
            let j = verify_dataset_part(&a.dataset, s, &root).map_err(|r| at(t, r))?;
            if let Some(tp) = slot_step.insert(j, t) {
                return Err(erf(NAME_DATASET_SLOT, format!("steps {tp} and {t} both open H_D slot {j}")));
            }
            slots.push(j);
        }
        let or_in = s.or14_in_root;
        let e = run(t, &bytes, Some(s.batch_digest), or_in).map_err(|w| rf(NAME_RUNNER, format!("step {t}: {w}")))?;
        let same = e.step == t && e.seal == seal && e.stmt_digest == digests[i];
        need(same, NAME_ECHO, || format!("step {t}: the child verified other bytes"))?;
        // Registered epochs have already pinned the version to TVF8STPC, so
        // matching the receipt requires all of that format's coverage checks.
        need(e.matches_gradient_receipt(version), NAME_WGRADS, || format!("step {t}: the child gradient verdict differs from the archive version"))?;
        opened.push(e);
    }
    Ok(F8EpochReport {
        steps: n as u32,
        start: *start,
        last_or14_out: ss[n - 1].or14_out_root,
        links: n - 1,
        obligations,
        epoch_digest: epoch_digest(&ss),
        opened,
        dataset_pinned: dataset_root.is_some(),
        slots,
        stmt_version: ss[0].stmt_version,
        ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

impl F8EpochReport {
    pub fn open(&self) -> Vec<String> {
        let mut v: Vec<String> = open_for_echoes(self.dataset_pinned, &self.opened).iter().map(|s| s.to_string()).collect();
        let (n, k) = (self.steps, self.opened.len());
        if self.links > 0 {
            v.push(format!(
                "each of the {} links OR14_out(t) = OR14_in(t + 1) is opened by 2 proofs: the multi-step simulator and the \
                 2-opening accounting are open (TV-C11)",
                self.links
            ));
            v.push(format!(
                "{n}-step soundness: the union bound over {n} step proofs costs log2 {n} = {:.2} bits; the per-step soundness \
                 ledger is not re-sized for it here",
                f64::from(n).log2()
            ));
        }
        if k < n as usize {
            let hd = if self.dataset_pinned { " (their batch digests not opened against H_D)" } else { "" };
            v.push(format!(
                "{} of {n} step proofs are not opened here: those steps are bound by their statements and the handoff \
                 obligations alone{hd}, and the prover's own manifest is no evidence for this verifier",
                n as usize - k
            ));
        }
        v
    }

    pub fn line(&self) -> String {
        let (n, l, k) = (self.steps, self.links, self.opened.len());
        let list = self.opened.iter().map(|e| e.step.to_string()).collect::<Vec<_>>().join(",");
        let ds = if self.dataset_pinned { format!("slots_distinct={}/{k}", self.slots.len()) } else { "unpinned".into() };
        format!(
            "TV_F8_EPOCH_VERIFY OK steps={n} statements={n}/{n} or14_links={l}/{l} obligations={}/{} start_pin={} \
             last_or14_out={} batches_distinct={n}/{n} or14_states_distinct={}/{} mr14_in_distinct={n}/{n} epoch_digest={} \
             stmt_byte={:#04x} proofs_opened={k}/{n} opened_steps=[{list}] dataset={ds} epoch_verify_ms={:.1}",
            self.obligations,
            6 * l,
            hex(&self.start),
            hex(&self.last_or14_out),
            n + 1,
            n + 1,
            hex(&self.epoch_digest),
            self.stmt_version,
            self.ms,
        )
    }

    pub fn banner(&self) -> String {
        let tag = dev_tag(self.stmt_version);
        let open = self.open();
        let items: Vec<&str> = open.iter().map(String::as_str).collect();
        let closed = closed_summary(all_gradient_bridges_checked(&self.opened));
        format!(
            "TV_F8_EPOCH VERIFIED{tag} steps={} proofs_opened={}/{} or14_links={}/{} | claim: {CLAIM} ({}), from a committed \
             start{tag} | closed by the epoch verifier: the committed start pin and the 6 handoff obligations on each link on \
             the exact statement bytes, distinct batches, OR14 states and MR14_in roots over all {} steps; on each opened \
             step, {closed} | open: {}",
            self.steps,
            self.opened.len(),
            self.steps,
            self.links,
            self.links,
            open.len(),
            self.steps,
            listing(&items)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::Zero;
    use crate::goldilocks::Ext as E;
    use zkml_verifier::fasr_next::{DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED, DEV_BUILD, STMT_DEV_C1B};

    #[test]
    fn registered_archive_requires_both_formats_at_each_step() {
        let latest = MASKED_ROW_ARCHIVE_VERSION;
        let optimizer = OPT19_FLOOR_BR14_MAGIC;
        for step in [1, 2] {
            require_registered_archive(step, latest, optimizer).unwrap();
            assert!(require_registered_archive(step, X0_FRAC_ARCHIVE_VERSION, optimizer).is_err());
            let older = require_registered_archive(step, OPERAND_ARCHIVE_VERSION, optimizer).unwrap_err();
            assert_eq!(older.name, NAME_REGISTERED_COVERAGE);
            assert!(older.why.starts_with(&format!("step {step}:")));

            let old_optimizer = require_registered_archive(step, latest, b"TVOPT19v4").unwrap_err();
            assert_eq!(old_optimizer.name, NAME_REGISTERED_COVERAGE);
            assert!(old_optimizer.why.starts_with(&format!("step {step}:")));
        }
    }
    use zkml_verifier::statement_v14::{DESIGN_M1_CHAIN, DESIGN_M1_STEP};

    fn leaves(f: u32) -> Vec<LeafFracs> {
        vec![LeafFracs { wq: vec![f; 4], wo: vec![f; 4], wk: vec![f], wv: vec![f], gate: f, up: f, down: f }; 8]
    }

    fn honest() -> (F8StepStatement, B8Bind, Opt19Facts) {
        let mut s = F8StepStatement::nano(1, STMT_DEV).unwrap();
        s.batch_digest = [0x11; 32];
        s.or14_in_root = [0xA0; 32];
        s.or14_out_root = [0xA1; 32];
        s.mr14_in_root = [0xB0; 32];
        s.fwd_stmt_digest = [0xC0; 32];
        s.bwd_stmt_digest = [0xD0; 32];
        let b = B8Bind {
            batch: [0x11; 32],
            mr14: [0xB0; 32],
            br14: [0xBB; 32],
            design: DESIGN_M1_CHAIN,
            fwd: [0xC0; 32],
            bwd: [0xD0; 32],
            leaves: leaves(12),
            w_unemb_frac: 11,
            stmt_version: STMT_DEV,
        };
        let pub_st = f8::build_pub_st(&b.leaves, b.w_unemb_frac).unwrap();
        let [lr, wd, b1, b2, eps, max_norm, clip_eps] = f8::NANO_HYPER;
        let o = Opt19Facts {
            or14_in: [0xA0; 32],
            or14_out: [0xA1; 32],
            mr14: [0xB0; 32],
            br14: [0xBB; 32],
            floor_br14_blocks: 0,
            pub_st,
            recipe_bits: [lr, wd, b1, b2, eps],
            step_t: 1,
            hyper_bits: hyper_at(1),
            clip_bits: [max_norm, clip_eps],
            line: "TV_OPT19 VERIFIED".into(),
            ms: 0.0,
        };
        (s, b, o)
    }

    #[test]
    fn nano_declared_step_requires_a_common_authenticated_gradient_root() {
        let (mut statement, mut backward, optimizer) = honest();
        statement.design = DESIGN_M1_STEP_DECLARED;
        backward.design = DESIGN_M1_CHAIN_DECLARED;
        assert_eq!(
            cross_bind(&statement, &backward, &optimizer).unwrap(),
            CROSS_CHECKS
        );

        // Model the facts returned by two independent section verifiers.
        // Each fact can be valid in isolation and they still have to agree.
        let other_optimizer = Opt19Facts {
            br14: [0xBC; 32],
            ..optimizer
        };
        let refusal = cross_bind(&statement, &backward, &other_optimizer).unwrap_err();
        assert_eq!(refusal.name, NAME_BR14_TIE);
    }

    /// The 8 AdamW words of the recipe at step `t`.
    fn hyper_at(t: u32) -> [u32; 8] {
        let [lr, wd, b1, b2, eps, ..] = f8::NANO_HYPER;
        let mut h = [0u32; 8];
        h.copy_from_slice(&fp32_rne_ref::adam_hyper(t, lr, wd, b1, b2, eps).unwrap().words()[..8]);
        h
    }

    fn seq() -> u32 {
        u32::from(f8::NANO_SHAPE.seq)
    }

    /// A registered tree of 256 slots holding `fill`.
    fn tree(fill: &[(u64, [u8; 32])]) -> dm::DatasetTree {
        let mut slots = vec![None; dm::N_SLOTS as usize];
        for &(j, d) in fill {
            slots[j as usize] = Some(d);
        }
        dm::DatasetTree::build(seq(), &slots).unwrap()
    }

    fn opening(t: &dm::DatasetTree, j: u64) -> Vec<u8> {
        t.open(j).unwrap().encode()
    }

    fn archive() -> F8StepArchive {
        F8StepArchive {
            stmt: honest().0.encode(),
            expect: vec![1, 2, 3],
            main_0xb8: vec![4; 40],
            head_b3: vec![5; 17],
            layers_b3: vec![6; 23],
            opt19: vec![7; 31],
            dataset: opening(&tree(&[(5, [0x11; 32])]), 5),
        }
    }

    // Framing data only; no claim that these messages verify a computation.
    fn wgrad_archive() -> F8WgradStepArchive {
        use crate::tv::b3_gemm_ver::{nano_br14_wgrad_rows, B3GemmProof};
        use crate::tv::b3_wgrad_wire::B3WgradMessage;
        let units = nano_br14_wgrad_rows().unwrap().into_iter().map(|row| {
            let plan = row.spec.plan().unwrap();
            B3WgradMessage {
                value: E::zero(),
                proof: B3GemmProof {
                    mu_t: E::zero(),
                    rounds: plan.degs.into_iter().map(|n| vec![E::zero(); n]).collect(),
                    finals: vec![E::zero(); row.spec.kind.n_atoms()],
                },
            }
        }).collect();
        F8WgradStepArchive { step: archive(), wgrads: B3WgradPayload { units } }
    }

    #[test]
    fn wgrad_archive_roundtrip_is_separate_from_legacy() {
        let archive = wgrad_archive();
        let legacy = archive.step.encode();
        check_archive_control(&legacy);
        check_archive_control(&archive.encode().unwrap());
        let (old, absent, old_seal) = decode_step_archive(&legacy).unwrap();
        assert_eq!(old, archive.step);
        assert!(absent.is_none());
        assert_eq!(old_seal, archive.step.seal());
        let bytes = archive.encode().unwrap();
        assert!(bytes.starts_with(WGRAD_ARCHIVE_MAGIC) && is_archive(&bytes));
        let (decoded, seal) = F8WgradStepArchive::decode(&bytes).unwrap();
        assert_eq!(decoded, archive);
        assert_eq!(seal, archive.seal().unwrap());
        assert_ne!(seal, old_seal);
        assert_eq!(decoded.encode().unwrap(), bytes);
        let (step, messages, dispatched_seal) = decode_step_archive(&bytes).unwrap();
        assert_eq!(step, archive.step);
        assert_eq!(messages, Some(archive.wgrads));
        assert_eq!(dispatched_seal, seal);
        assert!(F8StepArchive::decode(&bytes).is_err(), "legacy decoder stays legacy");
        let statement = F8StepStatement::decode(&step.stmt).unwrap();
        assert!(check_statement(&statement, F8Mode::Record).is_err(), "record admission stays disabled");
    }

    fn gradient_archive(legacy: &F8WgradStepArchive) -> F8GradientStepArchive {
        use crate::tv::b3_scatter_bridge::{B3ScatterProof, SCATTER_ROUNDS, SCATTER_ROUND_DEGREE};

        let scatter = B3ScatterProof {
            value: E::zero(),
            mu_t: E::zero(),
            rounds: vec![vec![E::zero(); SCATTER_ROUND_DEGREE]; SCATTER_ROUNDS],
            finals: [E::zero(); 2],
        }.encode().unwrap();
        let gradient_bridge = GradientBridgePayload { floors: [E::zero(); FLOOR_BLOCKS], h6_values: [E::zero(); 2], scatter, head_norms: None };
        F8GradientStepArchive { step: legacy.step.clone(), wgrads: legacy.wgrads.clone(), gradient_bridge }
    }

    // Exercise the actual single-step assembly and both pin checks without
    // depending on an H100 archive. The model and optimizer facts are fixtures,
    // so this checks the composition, not the underlying cryptographic proofs.
    #[cfg(feature = "stmt_dev")]
    #[test]
    fn f8_step_assembly_requires_s6_gradient_binding() {
        let (mut statement, b, mut optimizer) = honest();
        statement.design = DESIGN_M1_STEP_DECLARED;
        optimizer.floor_br14_blocks = FLOOR_BLOCKS;
        let mut archive = gradient_archive(&wgrad_archive());
        archive.step.stmt = statement.encode();
        let bytes = archive.encode().unwrap();
        let root = tree(&[(5, statement.batch_digest)]).root();
        let run = |o: &Opt19Facts, start: Option<[u8; 32]>| verify_f8_step_inner(
            &bytes, Some(statement.batch_digest), start, Some(root),
            &|raw, start, index| {
                assert_eq!(raw, archive.step.opt19);
                assert_eq!(*start, statement.or14_in_root);
                assert_eq!(index, statement.step_index);
                Ok(o.clone())
            },
            |a, wgrads, bridge| {
                assert_eq!(a, &archive.step);
                assert_eq!(wgrads.as_ref(), Some(&archive.wgrads));
                assert_eq!(bridge.as_ref(), Some(&archive.gradient_bridge));
                Ok(B8Facts {
                    batch: b.batch, mr14: b.mr14, br14: b.br14, design: DESIGN_M1_CHAIN_DECLARED,
                    fwd: b.fwd, bwd: b.bwd, leaves: b.leaves.clone(), w_unemb_frac: b.w_unemb_frac, stmt_version: b.stmt_version,
                    pins: String::new(), bwd_stmt: String::new(), bwd_line: String::new(), head_line: String::new(), layers_line: String::new(),
                    wgrad_claims_checked: 342, floor_br14_blocks: FLOOR_BLOCKS, scatter_bridge_checked: true,
                    attention_numerator_heads_checked: 0, a17_scale_slices_checked: 0, layer_row_scales_checked: 0, loss_numerators_checked: false,
                    mlp_up_layers_checked: 0, forward_operands_checked: 0, b2_silu_prime_checked: 0, gnf_a17_checked: 0, x0_frac_checked: 0,
                    masked_row_checked: false, operand_grids_checked: 0,
                    dgrad_gemms_checked: 0, dgrad_model_claims_checked: 0, ms: 0.0,
                })
            },
        );
        let pinned = Some(statement.or14_in_root);
        let ok = run(&optimizer, pinned).unwrap();
        assert!(!step_banner(&ok).contains(F8_OPEN_NO_START));
        assert!(step_banner(&run(&optimizer, None).unwrap()).contains(F8_OPEN_NO_START));
        assert_eq!((ok.checks, ok.pins, ok.slot_idx), (CROSS_CHECKS, STEP_PINS, Some(5)));
        optimizer.br14 = [0xA5; 32];
        let refusal = run(&optimizer, pinned).err().expect("inconsistent optimizer BR14 accepted");
        assert_eq!(refusal.name, NAME_BR14_TIE);
    }

    #[test]
    fn gradient_archive_roundtrips_its_mandatory_bridge_and_seal() {
        let legacy = wgrad_archive();
        let archive = gradient_archive(&legacy);
        let bytes = archive.encode().unwrap();
        assert!(is_archive(&bytes));
        assert_eq!(F8GradientStepArchive::decode(&bytes).unwrap(), (archive.clone(), archive.seal().unwrap()));
        assert_eq!(
            decode_step_archive_with_gradient_bridge(&bytes).unwrap(),
            (archive.step.clone(), Some(archive.wgrads.clone()), Some(archive.gradient_bridge.clone()), archive.seal().unwrap()),
        );
        assert!(F8WgradStepArchive::decode(&bytes).is_err());
        assert!(F8GradientStepArchive::decode(&legacy.encode().unwrap()).is_err());
        let bridge_len_at = legacy.encode().unwrap().len() - 32;
        let mut missing = bytes;
        missing[bridge_len_at..bridge_len_at + 8].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(F8GradientStepArchive::decode(&missing).unwrap_err().name, NAME_ARCHIVE);
    }

    #[test]
    fn head_archive_roundtrips_with_distinct_framing_and_seal() {
        use crate::tv::b3_gradient_bridge::HeadNormMessages;

        let legacy = gradient_archive(&wgrad_archive());
        let mut archive = legacy.clone();
        // The section verifier validates the two nested proofs. This test
        // exercises the outer framing and binds both opaque payloads.
        archive.gradient_bridge.head_norms = Some(HeadNormMessages {
            hn1: vec![1, 2],
            hn2: vec![3, 4, 5],
            joined: None,
        });
        let bytes = archive.encode().unwrap();
        let seal = archive.seal().unwrap();
        assert!(bytes.starts_with(HEAD_ARCHIVE_MAGIC) && is_archive(&bytes));
        assert_ne!(seal, legacy.seal().unwrap());
        assert_eq!(F8GradientStepArchive::decode(&bytes).unwrap(), (archive, seal));
        assert!(F8WgradStepArchive::decode(&bytes).is_err());

        let mut old_header = bytes;
        old_header[..8].copy_from_slice(GRADIENT_ARCHIVE_MAGIC);
        old_header[8..12].copy_from_slice(&GRADIENT_ARCHIVE_VERSION.to_le_bytes());
        assert!(F8GradientStepArchive::decode(&old_header).is_err());
    }

    #[test]
    fn head_archive_receipt_requires_both_normalizers_and_guard() {
        let prefix = "TV_F8_STEP VERIFIED archive=TVF8STP5 b3_wgrad_claims=342/342 \
                      floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2";
        let receipt = |suffix: &str| {
            F8StepEcho {
                step: 1,
                seal: [5; 32],
                stmt_digest: [6; 32],
                line: format!("{prefix}{suffix}"),
            }
        };
        assert!(!receipt(" head_norms=2/2").checked_nano_head_bridge());
        assert!(!receipt(" head_norms=1/2 dlogits_a17_domain=1/1").checked_nano_head_bridge());
        let complete = receipt(" head_norms=2/2 dlogits_a17_domain=1/1");
        assert!(complete.checked_nano_head_bridge());
        assert!(complete.checked_nano_gradient_bridge());
        let open = open_for_echoes(true, &[complete]);
        assert!(!open.contains(&F8_HEAD_OPEN));
        assert!(open.contains(&F8_HEAD_NORMS_JOINED));
    }

    fn check_archive_control(original: &[u8]) {
        let (mut step, messages, bridge, seal) = decode_step_archive_with_gradient_bridge(original).unwrap();
        let mut statement = F8StepStatement::decode(&step.stmt).unwrap();
        statement.design = DESIGN_M1_STEP_DECLARED;
        statement.hyper[5] = 2f32.to_bits();
        step.stmt = statement.encode();
        let bytes = encode_control_archive(step.clone(), messages.clone(), bridge.clone()).unwrap();
        assert_eq!(bytes[..12], original[..12]);
        let (decoded, retained, links, fresh_seal) = decode_step_archive_with_gradient_bridge(&bytes).unwrap();
        assert_eq!((decoded, retained, links), (step, messages, bridge));
        assert_ne!(fresh_seal, seal);
        if DEV_BUILD {
            let err = verify_f8_step(&bytes, None, None, None, &|_, _, _| panic!("invalid recipe reached optimizer"))
                .err().expect("invalid recipe accepted");
            assert_eq!(err.name, NAME_STMT);
            assert!(err.why.contains("hyper words"), "{}", err.line());
        }
    }

    #[test]
    fn joined_archive_roundtrip_preserves_all_consumption_messages() {
        use crate::tv::b3_gradient_bridge::{HeadNormMessages, JoinedBackwardMessages};
        let mut archive = gradient_archive(&wgrad_archive());
        archive.gradient_bridge.head_norms = Some(HeadNormMessages {
            hn1: vec![1, 2],
            hn2: vec![3, 4, 5],
            joined: Some(JoinedBackwardMessages {
                head_tail: [E::from(1u64), E::from(2u64)], ce_denom: E::from(3u64),
                interlayer: std::array::from_fn(|i| E::from(i as u64 + 4)),
                attention_numerators: None,
                a17_scales: None,
                row_scales: None,
                loss_numerators: None,
                up_values: None,
                dgrad: None,
                forward_operands: None,
                normed_operands: None,
                b2_silu_prime: None,
                gnf_a17: None,
                x0_frac: None,
            }),
        });
        let bytes = archive.encode().unwrap();
        let seal = archive.seal().unwrap();
        assert!(bytes.starts_with(JOINED_ARCHIVE_MAGIC) && is_archive(&bytes));
        assert_eq!(F8GradientStepArchive::decode(&bytes).unwrap(), (archive.clone(), seal));

        let mut extended = archive.clone();
        let joined = extended.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.attention_numerators = Some(std::array::from_fn(|i| E::from(i as u64 + 11)));
        joined.row_scales = Some(std::array::from_fn(|i| E::from(i as u64 + 43)));
        joined.a17_scales = Some(vec![6, 7, 8]);
        joined.loss_numerators = Some(vec![9, 10]);
        joined.up_values = Some(std::array::from_fn(|i| E::from(i as u64 + 59)));
        let bytes = extended.encode().unwrap();
        assert!(bytes.starts_with(EXTENDED_ARCHIVE_MAGIC) && is_archive(&bytes));
        assert_eq!(F8GradientStepArchive::decode(&bytes).unwrap(), (extended.clone(), extended.seal().unwrap()));

        let mut operands = extended;
        let joined = operands.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.dgrad = Some(crate::tv::b3_dgrad::B3DgradPayload {
            layers: (0..crate::tv::f8_contract::N_LAYERS as u32).map(|layer| {
                crate::tv::b3_dgrad::specs(layer).map(|spec| {
                    let plan = spec.plan().unwrap();
                    crate::tv::b3_dgrad::DgradMessage {
                        value: E::zero(),
                        proof: crate::tv::b3_gemm_ver::B3GemmProof {
                            mu_t: E::zero(),
                            rounds: plan.degs.into_iter().map(|degree| vec![E::zero(); degree]).collect(),
                            finals: vec![E::zero(); spec.kind.n_atoms()],
                        },
                    }
                }).collect()
            }).collect(),
        });
        joined.forward_operands = Some(crate::tv::b3_forward_operands::ForwardOperandPayload {
            legacy_frac: Some([14; crate::tv::b3_forward_operands::GRID_COUNT]),
            values: [[E::zero(); crate::tv::b3_forward_operands::PER_LAYER]; crate::tv::f8_contract::N_LAYERS],
            gate_codes: [E::zero(); crate::tv::f8_contract::N_LAYERS],
        });
        joined.normed_operands = Some([[E::zero(); crate::tv::b3_normed_operands::PER_LAYER]; crate::tv::f8_contract::N_LAYERS]);
        let bytes = operands.encode().unwrap();
        let operand_seal = operands.seal().unwrap();
        assert!(bytes.starts_with(OPERAND_ARCHIVE_MAGIC) && is_archive(&bytes));
        assert_eq!(F8GradientStepArchive::decode(&bytes).unwrap(), (operands.clone(), operand_seal));
        let mut derivative = operands.clone();
        let joined = derivative.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.b2_silu_prime = Some(std::array::from_fn(|i| E::from(i as u64 + 73)));
        let derivative_bytes = derivative.encode().unwrap();
        let derivative_seal = derivative.seal().unwrap();
        assert!(derivative_bytes.starts_with(B2_SILU_ARCHIVE_MAGIC) && is_archive(&derivative_bytes));
        assert_ne!(derivative_seal, operand_seal);
        assert_eq!(F8GradientStepArchive::decode(&derivative_bytes).unwrap(), (derivative.clone(), derivative_seal));
        derivative.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap().gnf_a17 = Some(vec![7; 32]);
        let gnf_bytes = derivative.encode().unwrap();
        let gnf_seal = derivative.seal().unwrap();
        assert!(gnf_bytes.starts_with(GNF_A17_ARCHIVE_MAGIC) && is_archive(&gnf_bytes));
        assert_ne!(gnf_seal, derivative_seal);
        assert_eq!(F8GradientStepArchive::decode(&gnf_bytes).unwrap(), (derivative.clone(), gnf_seal));
        let mut x0 = derivative;
        let joined = x0.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.x0_frac = Some(vec![8; 40]);
        let x0_bytes = x0.encode().unwrap();
        let x0_seal = x0.seal().unwrap();
        assert!(x0_bytes.starts_with(X0_FRAC_ARCHIVE_MAGIC) && is_archive(&x0_bytes));
        assert_ne!(x0_seal, gnf_seal);
        assert_eq!(F8GradientStepArchive::decode(&x0_bytes).unwrap(), (x0.clone(), x0_seal));
        check_archive_control(&x0_bytes);
        let mut masked = x0.clone();
        let joined = masked.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.forward_operands.as_mut().unwrap().legacy_frac = None;
        let masked_bytes = masked.encode().unwrap();
        let masked_seal = masked.seal().unwrap();
        assert!(masked_bytes.starts_with(MASKED_ROW_ARCHIVE_MAGIC) && is_archive(&masked_bytes));
        assert_eq!(masked_bytes.len() + crate::tv::b3_forward_operands::GRID_COUNT, x0_bytes.len());
        assert_ne!(masked_seal, x0_seal);
        assert_eq!(F8GradientStepArchive::decode(&masked_bytes).unwrap(), (masked.clone(), masked_seal));
        check_archive_control(&masked_bytes);
        let mut mislabeled = x0_bytes.clone();
        mislabeled[..12].copy_from_slice(&masked_bytes[..12]);
        assert!(F8GradientStepArchive::decode(&mislabeled).is_err());
        masked.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap().x0_frac = None;
        assert!(masked.encode().is_err());
        let joined = x0.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.x0_frac = Some(Vec::new());
        assert!(x0.encode().is_err());
        let joined = x0.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap();
        joined.x0_frac = Some(vec![8; 40]);
        joined.gnf_a17 = None;
        assert!(x0.encode().is_err());
        let mut incomplete = operands;
        incomplete.gradient_bridge.head_norms.as_mut().unwrap().joined.as_mut().unwrap().normed_operands = None;
        assert!(incomplete.encode().is_err());

        let mut previous = archive;
        previous.gradient_bridge.head_norms.as_mut().unwrap().joined = None;
        assert!(previous.encode().unwrap().starts_with(HEAD_ARCHIVE_MAGIC));
        assert_ne!(previous.seal().unwrap(), seal);
    }

    #[test]
    fn joined_archive_receipt_requires_every_connection() {
        let prefix = "TV_F8_STEP VERIFIED archive=TVF8STP6 b3_wgrad_claims=342/342 floor_br14_blocks=9/9 \
                      optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2 head_norms=2/2 dlogits_a17_domain=1/1";
        let links = ["head_tail=2/2", "interlayer=7/7", "ce_denom_rows=255/255", "attention_denom_layers=8/8", "vjp_frac_layers=8/8"];
        let receipt = |line: String| F8StepEcho { step: 1, seal: [5; 32], stmt_digest: [6; 32], line };
        let echo = receipt(format!("{prefix} {}", links.join(" ")));
        assert!(echo.checked_nano_backward_joins());
        assert!(echo.checked_nano_head_bridge());
        let extended = format!(
            "{} attention_numerator_heads=32/32 dlogits_a17_scale_slices=4/4 \
             layer_row_scales=16/16 mlp_up_layers=8/8 attention_prob_transposes=8/8 loss_numerator_rows=255/255",
            echo.line.replace("TVF8STP6", "TVF8STP7"),
        );
        assert!(receipt(extended.clone()).checked_nano_extended_backward());
        assert!(!receipt(extended.replace("loss_numerator_rows=255/255", "")).checked_nano_extended_backward());
        assert!(!receipt(extended.clone()).checked_nano_backward_operands());
        let operand_checks = ["b3_forward_operands=112/112", "b3_dgrad_gemms=88/88", "b3_dgrad_model_claims=56/56"];
        let v8 = format!("{} {}", extended.replace("TVF8STP7", "TVF8STP8"), operand_checks.join(" "));
        let full = receipt(v8.clone());
        assert!(full.checked_nano_backward_operands());
        assert!(full.checked_nano_extended_backward());
        assert!(open_for_echoes(true, &[full]).contains(&F8_LAYERS_OPERANDS_JOINED));
        for omitted in operand_checks {
            assert!(!receipt(v8.replace(omitted, "")).checked_nano_backward_operands());
        }
        let v9 = v8.replace("TVF8STP8", "TVF8STP9");
        assert!(!receipt(v9.clone()).checked_nano_b2_silu_prime());
        assert!(!receipt(format!("{v9} b2_silu_prime_layers=7/8")).checked_nano_b2_silu_prime());
        let complete_derivative = receipt(format!("{v9} b2_silu_prime_layers=8/8"));
        assert!(complete_derivative.checked_nano_b2_silu_prime());
        assert!(complete_derivative.checked_nano_backward_operands());
        assert!(open_for_echoes(true, &[complete_derivative.clone()]).contains(&F8_B2_SILU_JOINED));
        let gnf = complete_derivative.line.replace("TVF8STP9", "TVF8STPA");
        assert!(!receipt(gnf.clone()).checked_nano_gnf_a17());
        assert!(!receipt(format!("{gnf} gnf_a17_openings=1/2")).checked_nano_gnf_a17());
        let gnf_complete = receipt(format!("{gnf} gnf_a17_openings=2/2"));
        assert!(gnf_complete.checked_nano_gnf_a17());
        assert!(gnf_complete.checked_nano_b2_silu_prime());
        let open = open_for_echoes(true, std::slice::from_ref(&gnf_complete));
        assert!(open.contains(&F8_B2_A17_JOINED));
        assert!(open.contains(&F8_X0_FRAC_OPEN));
        let x0 = gnf_complete.line.replace("TVF8STPA", "TVF8STPB");
        assert!(!receipt(format!("{x0} design=0xf9")).checked_nano_x0_frac());
        assert!(!receipt(format!("{x0} design=0xf8 x0_frac_openings=1/1")).checked_nano_x0_frac());
        assert!(!receipt(format!("{x0} design=0xf9 x0_frac_openings=0/1")).checked_nano_x0_frac());
        assert!(!receipt(format!("{x0} design=0xf9 x0_frac_openings=1/1 x0_frac_openings=1/1")).checked_nano_x0_frac());
        let x0_complete = receipt(format!("{x0} design=0xf9 x0_frac_openings=1/1"));
        assert!(x0_complete.checked_nano_x0_frac());
        assert!(!x0_complete.checked_nano_masked_row());
        let masked = x0_complete.line.replace("TVF8STPB", "TVF8STPC");
        let full = receipt(format!("{masked} masked_loss_row=1/1 operand_grids=5/5"));
        assert!(full.checked_nano_masked_row());
        assert!(open_for_echoes(true, std::slice::from_ref(&full)).contains(&F8_LAYERS_BOUND_GRIDS));
        assert!(open_for_echoes(true, &[full, x0_complete.clone()]).contains(&F8_LAYERS_OPERANDS_JOINED));
        for incomplete in ["masked_loss_row=1/1", "operand_grids=5/5",
            "masked_loss_row=0/1 operand_grids=5/5", "masked_loss_row=1/1 operand_grids=4/5",
            "masked_loss_row=1/1 operand_grids=5/5 operand_grids=5/5"] {
            assert!(!receipt(format!("{masked} {incomplete}")).checked_nano_masked_row());
        }
        assert!(x0_complete.checked_nano_gnf_a17());
        assert!(!open_for_echoes(true, std::slice::from_ref(&x0_complete)).contains(&F8_X0_FRAC_OPEN));
        assert!(open_for_echoes(true, &[x0_complete, gnf_complete]).contains(&F8_X0_FRAC_OPEN));
        assert!(!open.contains(&F8_A17_OPEN));
        for ignored in links {
            let others = links.into_iter().filter(|link| *link != ignored).collect::<Vec<_>>().join(" ");
            assert!(!receipt(format!("{prefix} {others}")).checked_nano_backward_joins());
        }
    }

    #[test]
    fn gradient_archive_receipt_requires_all_checked_producers_and_optimizer() {
        let receipt = |extra: &str| {
            let line = format!("TV_F8_STEP VERIFIED step=1 seal={} stmt={} {extra}", hex(&[5; 32]), hex(&[6; 32]));
            F8StepEcho::parse(&line).unwrap()
        };
        let v3 = receipt("archive=TVF8STP3 b3_wgrad_claims=342/342");
        assert!(!v3.checked_nano_gradient_bridge());
        let prefix = "archive=TVF8STP4 b3_wgrad_claims=342/342 floor_br14_blocks=9/9";
        assert!(!receipt(&format!("{prefix} scatter_bridge=1/1")).checked_nano_gradient_bridge());
        let v4_without_h6 = receipt(&format!("{prefix} optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1"));
        assert!(!v4_without_h6.checked_nano_gradient_bridge());
        let v4 = receipt(&format!("{prefix} optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2"));
        assert!(v4.checked_nano_gradient_bridge());
        let open = open_for_echoes(true, std::slice::from_ref(&v4));
        assert!(!open.contains(&F8_LEGACY_GRADIENT_OPEN));
        assert!(!open.contains(&F8_LEGACY_HEAD_OPEN));
        assert!(open.contains(&F8_HEAD_OPEN));
        assert!(open.contains(&F8_LAYERS_OPEN));
        assert!(open_for_echoes(true, &[v3, v4]).contains(&F8_WGRAD_REMAINING));
    }

    #[test]
    fn gradient_archive_chain_binds_its_receipts_to_both_steps() {
        if !DEV_BUILD {
            return;
        }
        let statements = epoch_chain(2);
        let start = statements[0].or14_in_root;
        let bytes: Vec<_> = statements.iter().map(|statement| {
            let mut archive = gradient_archive(&wgrad_archive());
            archive.step.stmt = statement.encode();
            archive.encode().unwrap()
        }).collect();
        let receipt = |step: u32, archive: &[u8], scatter: &str| {
            let (archive, seal) = F8GradientStepArchive::decode(archive).unwrap();
            let stmt_digest = F8StepStatement::decode(&archive.step.stmt).unwrap().digest();
            let line = format!(
                "TV_F8_STEP VERIFIED archive=TVF8STP4 b3_wgrad_claims=342/342 floor_br14_blocks=9/9 \
                 optimizer_floor_br14_blocks=9/9 scatter_bridge={scatter} h6_handoff=2/2",
            );
            F8StepEcho { step, seal, stmt_digest, line }
        };
        let complete = |k: u32, archive: &[u8], _, _| Ok(receipt(k, archive, "1/1"));
        let report = verify_f8_m2_chain(&bytes[0], &bytes[1], &start, None, None, None, &complete).unwrap();
        assert!(report.steps.iter().all(F8StepEcho::checked_nano_gradient_bridge));
        assert!(!report.open().contains(&F8_LEGACY_GRADIENT_OPEN));
        let incomplete = |k: u32, archive: &[u8], _, _| Ok(receipt(k, archive, if k == 1 { "1/1" } else { "0/1" }));
        let err = verify_f8_m2_chain(&bytes[0], &bytes[1], &start, None, None, None, &incomplete).unwrap_err();
        assert_eq!(err.name, NAME_WGRADS);
    }

    #[test]
    fn wgrad_archive_requires_exact_version_part_length_and_seal() {
        let archive = wgrad_archive();
        let bytes = archive.encode().unwrap();
        let mut other = bytes.clone();
        other[8..12].copy_from_slice(&ARCHIVE_VERSION.to_le_bytes());
        assert_eq!(F8WgradStepArchive::decode(&other).unwrap_err().name, NAME_ARCHIVE);
        let length_at = 12 + F8_STMT_LEN + archive.step.parts().iter().map(|p| 8 + p.len()).sum::<usize>();
        let mut other = bytes.clone();
        other[length_at..length_at + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(F8WgradStepArchive::decode(&other).unwrap_err().why.starts_with("part b3_wgrads:"));
        let mut other = bytes.clone();
        other[length_at..length_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(F8WgradStepArchive::decode(&other).unwrap_err().why.starts_with("part b3_wgrads:"));
        let mut other = bytes.clone();
        other[length_at + 8] ^= 1;
        assert_eq!(F8WgradStepArchive::decode(&other).unwrap_err().name, NAME_WGRADS);
        let mut other = bytes.clone();
        other[length_at + 8 + 12] = 1; // canonical changed output value
        assert_eq!(F8WgradStepArchive::decode(&other).unwrap_err().name, NAME_SEAL);
        assert_eq!(F8WgradStepArchive::decode(&bytes[..bytes.len() - 1]).unwrap_err().why, "truncated archive");
        let mut other = bytes;
        other.push(0);
        assert_eq!(F8WgradStepArchive::decode(&other).unwrap_err().why, "1 trailing bytes");
    }

    #[test]
    fn wgrad_reporting_requires_complete_composed_count_and_keeps_remaining_conditions() {
        let legacy = step_open(true);
        assert!(legacy.contains(&F8_LEGACY_GRADIENT_OPEN));
        assert_eq!(step_open_with_wgrads(true, ARCHIVE_VERSION, NANO_BR14_WGRAD_CLAIMS), legacy);
        assert_eq!(step_open_with_wgrads(true, WGRAD_ARCHIVE_VERSION, 0), legacy);
        assert_eq!(step_open_with_wgrads(true, WGRAD_ARCHIVE_VERSION, NANO_BR14_WGRAD_CLAIMS - 1), legacy);
        let complete = step_open_with_wgrads(true, WGRAD_ARCHIVE_VERSION, NANO_BR14_WGRAD_CLAIMS);
        assert!(!complete.contains(&F8_LEGACY_GRADIENT_OPEN));
        assert!(complete.contains(&F8_WGRAD_REMAINING));
        assert!(F8_WGRAD_REMAINING.contains("FLOOR") && F8_WGRAD_REMAINING.contains("scatter"));
        assert_eq!(complete.len(), legacy.len());
        let echo = |extra: &str| {
            let line = format!("TV_F8_STEP VERIFIED step=1 seal={} stmt={} {extra}", hex(&[5; 32]), hex(&[6; 32]));
            F8StepEcho::parse(&line).unwrap()
        };
        let current = echo("archive=TVF8STP3 b3_wgrad_claims=342/342");
        assert!(current.checked_nano_wgrads());
        assert!(!echo("archive=TVF8STP3 b3_wgrad_claims=341/342").checked_nano_wgrads());
        assert_eq!(open_for_echoes(true, std::slice::from_ref(&current)), complete);
        let mixed = open_for_echoes(true, &[echo(""), current]);
        assert!(mixed.contains(&F8_WGRAD_REMAINING) && mixed.contains(&F8_LEGACY_GRADIENT_OPEN));
    }

    fn check_words(text: &str) {
        let low = text.to_lowercase();
        for bad in ["zero knowledge", "zero-knowledge", "zero-waiver", "zero waiver", "\u{2014}"] {
            assert!(!low.contains(bad), "`{bad}` in {text}");
        }
    }

    #[test]
    fn archive_round_trip_and_strict_decode() {
        let a = archive();
        let b = a.encode();
        let (d, seal) = F8StepArchive::decode(&b).unwrap();
        assert_eq!((d, seal), (a.clone(), a.seal()));
        assert!(is_archive(&b) && !is_archive(&a.stmt));
        let mut n = 0;
        let mut bad = b.clone();
        bad[0] ^= 1;
        assert_eq!(F8StepArchive::decode(&bad).unwrap_err().name, NAME_ARCHIVE);
        let mut v1 = b.clone();
        v1[8] = 1;
        assert!(F8StepArchive::decode(&v1).unwrap_err().why.contains("archive version 1"));
        let mut stp1 = b.clone();
        stp1[7] = b'1';
        assert!(F8StepArchive::decode(&stp1).unwrap_err().why.contains("owed TVF8STP2"));
        let mut long = b.clone();
        long.push(0);
        assert_eq!(F8StepArchive::decode(&long).unwrap_err().why, "1 trailing bytes");
        assert_eq!(F8StepArchive::decode(&b[..b.len() - 1]).unwrap_err().why, "truncated archive");
        let mut empty = a.clone();
        empty.head_b3.clear();
        assert!(F8StepArchive::decode(&empty.encode()).unwrap_err().why.starts_with("part head_b3: 0 bytes"));
        let mut no_ds = a.clone();
        no_ds.dataset.clear();
        assert_eq!(F8StepArchive::decode(&no_ds.encode()).unwrap().0, no_ds, "no H_D registered: an empty dataset part");
        let ds_edits: [fn(&mut Vec<u8>); 3] = [|d| d.push(0), |d| d[0] ^= 1, |d| d[24] = 7];
        for edit in ds_edits {
            let mut m = a.clone();
            edit(&mut m.dataset);
            let e = F8StepArchive::decode(&m.encode()).unwrap_err();
            assert!(e.name == NAME_ARCHIVE && e.why.starts_with("part dataset: "), "{}", e.line());
        }
        for at in [12, 12 + F8_STMT_LEN + 9, b.len() / 2, b.len() - 40, b.len() - 1] {
            let mut f = b.clone();
            f[at] ^= 0x40;
            let e = F8StepArchive::decode(&f).unwrap_err();
            assert!(e.name == NAME_SEAL || e.name == NAME_ARCHIVE, "byte {at}: {}", e.line());
            n += 1;
        }
        assert_eq!(n, 5);
    }

    #[test]
    fn seal_binds_every_part_and_its_boundary() {
        let a = archive();
        let base = a.seal();
        let mut seen = vec![base];
        for i in 0..N_PARTS {
            let mut m = a.clone();
            m.parts_mut()[i][0] ^= 1;
            seen.push(m.seal());
        }
        let mut m = a.clone();
        m.stmt[200] ^= 1;
        seen.push(m.seal());
        let mut shift = a.clone();
        let x = shift.main_0xb8.pop().unwrap();
        shift.head_b3.insert(0, x);
        seen.push(shift.seal());
        let mut shift = a.clone();
        let x = shift.opt19.pop().unwrap();
        shift.dataset.insert(0, x);
        seen.push(shift.seal());
        let mut m = a.clone();
        m.dataset.clear();
        seen.push(m.seal());
        let mut uniq = seen.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), seen.len(), "every edit moves the seal");
    }

    #[test]
    fn statement_pins_by_build_mode() {
        let (s, _, _) = honest();
        assert!(check_statement(&s, F8Mode::Dev).is_ok());
        let e = check_statement(&s, F8Mode::Record).unwrap_err();
        assert!(e.name == NAME_STMT && e.why.contains("0xf4 is DEV, not of record"), "{}", e.line());
        let mut c = s.clone();
        c.stmt_version = 4;
        assert!(check_statement(&c, F8Mode::Record).unwrap_err().why.contains("no record statement byte admits design 0xf8"));
        c.design = DESIGN_M1_STEP_DECLARED;
        let e = check_statement(&c, F8Mode::Record).unwrap_err();
        assert!(e.why.contains("design 0xf9") && e.why.contains("backward-to-optimizer authentication is incomplete"), "{}", e.line());
        assert!(check_statement(&c, F8Mode::Dev).unwrap_err().why.contains("is not 0xf4 or 0xf5"));
        let edits: [fn(&mut F8StepStatement); 9] = [
            |s| s.design = DESIGN_M1_CHAIN,
            |s| s.shape.batch_seqs = 32,
            |s| s.hyper[0] ^= 1,
            |s| s.gain_word = 0,
            |s| s.layout_digest[0] ^= 1,
            |s| s.step_index = 0,
            |s| s.or14_out_root = s.or14_in_root,
            |s| s.fwd_stmt_digest = [0; 32],
            |s| s.n_trainable = 58,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut m = s.clone();
            edit(&mut m);
            assert_eq!(check_statement(&m, F8Mode::Dev).unwrap_err().name, NAME_STMT, "edit {i}");
        }
        let mut c1b = s.clone();
        c1b.stmt_version = STMT_DEV_C1B;
        assert!(check_statement(&c1b, F8Mode::Dev).is_ok());
    }

    #[test]
    fn cross_bind_refuses_each_mismatch_by_name() {
        let (s, b, o) = honest();
        assert_eq!(cross_bind(&s, &b, &o).unwrap(), CROSS_CHECKS - 1, "0xf8 skips the declared site");
        type Edit = fn(&mut F8StepStatement, &mut B8Bind, &mut Opt19Facts);
        let cases: [(&str, Edit, &str); 18] = [
            ("forward digest", |_, b, _| b.fwd[3] ^= 1, NAME_FWD),
            ("backward digest", |s, _, _| s.bwd_stmt_digest[0] ^= 1, NAME_BWD),
            ("batch", |_, b, _| b.batch = [0x22; 32], NAME_BATCH),
            ("statement byte", |_, b, _| b.stmt_version = STMT_DEV_C1B, NAME_STMT_TIE),
            ("OR14_in", |_, _, o| o.or14_in[0] ^= 1, NAME_OR14_IN),
            ("OR14_out", |_, _, o| o.or14_out = [0xA2; 32], NAME_OR14_OUT),
            ("MR14_in", |_, _, o| o.mr14[31] ^= 1, NAME_MR14_IN),
            ("recipe words", |_, _, o| o.recipe_bits[0] ^= 1, NAME_RECIPE),
            ("wrong AdamW step_t", |_, _, o| o.step_t = 2, NAME_STEP_T),
            ("step past the cap", |s, _, o| (s.step_index, o.step_t) = (MAX_STEP_T + 1, MAX_STEP_T + 1), NAME_STEP_T),
            ("step 2 with the step-1 hyper words", |s, _, o| (s.step_index, o.step_t) = (2, 2), NAME_HYPER),
            ("hyper word wdfac", |_, _, o| o.hyper_bits[0] ^= 1, NAME_HYPER),
            ("hyper word bc2s", |_, _, o| o.hyper_bits[5] ^= 1, NAME_HYPER),
            ("hyper word negstep", |_, _, o| o.hyper_bits[7] ^= 1, NAME_HYPER),
            ("clip word max_norm", |_, _, o| o.clip_bits[0] ^= 1, NAME_CLIP),
            ("PubST of 1 forward tensor", |_, b, _| b.leaves[3].gate += 1, NAME_PUB_ST),
            ("PubST of the embedding", |_, b, _| b.w_unemb_frac += 1, NAME_PUB_ST),
            ("forward Wq per-head fracs differ", |_, b, _| b.leaves[0].wq[2] += 1, NAME_PUB_ST),
        ];
        let mut n = 0;
        for (what, edit, name) in cases {
            let (mut s, mut b, mut o) = honest();
            edit(&mut s, &mut b, &mut o);
            let e = cross_bind(&s, &b, &o).expect_err(what);
            assert_eq!((e.class, e.name), (CLASS_STEP, name), "{what}: {}", e.line());
            n += 1;
        }
        assert_eq!(n, 18);
        for t in [2, 3, 1_000] {
            let (mut s, b, mut o) = honest();
            (s.step_index, o.step_t, o.hyper_bits) = (t, t, hyper_at(t));
            assert_eq!(cross_bind(&s, &b, &o).unwrap(), CROSS_CHECKS - 1, "step {t}");
            assert_ne!(hyper_at(t), hyper_at(1), "step {t}: the words follow t");
        }
    }

    /// `cross_bind` with 1 named site off (the paired mutant).
    fn cross_bind_without(site: &'static str, s: &F8StepStatement, b: &B8Bind, o: &Opt19Facts) -> StepRes<usize> {
        SKIP_SITE.with(|c| c.set(Some(site)));
        let r = cross_bind(s, b, o);
        SKIP_SITE.with(|c| c.set(None));
        r
    }

    /// F-model-swap at the wire: the 0xB8 proof ran on a model other than
    /// the one the optimizer opened as MR14_in. Refused at the MR14 tie; the
    /// mutant without that site accepts; the honest twin accepts.
    #[test]
    fn f_model_swap_refused_at_mr14_tie_and_mutant_accepts() {
        let (s, b, o) = honest();
        assert_eq!(s.design, DESIGN_M1_STEP);
        assert_eq!(cross_bind(&s, &b, &o).unwrap(), CROSS_CHECKS - 1, "honest twin");
        type Edit = fn(&mut F8StepStatement, &mut B8Bind, &mut Opt19Facts);
        let cases: [(&str, Edit, &str); 7] = [
            ("0xB8 proof on a swapped model", |_, b, _| b.mr14 = [0xE1; 32], NAME_MR14_TIE),
            ("1-bit flip in the 0xB8 MR14 record", |_, b, _| b.mr14[0] ^= 1, NAME_MR14_TIE),
            ("0xB8 proof on a swapped boundary", |_, b, _| b.br14 = [0xE2; 32], NAME_BR14_TIE),
            ("optimizer opened another BR14", |_, _, o| o.br14[31] ^= 1, NAME_BR14_TIE),
            ("0xf8 step on a 0xb9 proof", |_, b, _| b.design = DESIGN_M1_CHAIN_DECLARED, NAME_DESIGN_PAIR),
            ("0xf9 step on a 0xb8 proof", |s, _, _| s.design = DESIGN_M1_STEP_DECLARED, NAME_DESIGN_PAIR),
            ("0xf8 step on a 0xf8 design", |_, b, _| b.design = DESIGN_M1_STEP, NAME_DESIGN_PAIR),
        ];
        let mut n = 0;
        for (what, edit, name) in cases {
            let (mut s, mut b, mut o) = honest();
            edit(&mut s, &mut b, &mut o);
            let e = cross_bind(&s, &b, &o).expect_err(what);
            assert_eq!((e.class, e.name), (CLASS_STEP, name), "{what}: {}", e.line());
            assert_eq!(cross_bind_without(name, &s, &b, &o), Ok(CROSS_CHECKS - 1), "{what}: the mutant without {name} must accept");
            n += 1;
        }
        let (mut s9, mut b9, o9) = honest();
        (s9.design, b9.design) = (DESIGN_M1_STEP_DECLARED, DESIGN_M1_CHAIN_DECLARED);
        assert!(check_statement(&s9, F8Mode::Dev).is_ok(), "0xf9 statement pins");
        assert_eq!(cross_bind(&s9, &b9, &o9).unwrap(), CROSS_CHECKS, "honest 0xf9 with 0xb9");
        println!("F8_WIRE_TIES refused={n} of 7 mutants_accepted={n} honest_twins=2 cross_checks={CROSS_CHECKS}");
        assert_eq!(n, 7);
    }

    /// F-scale at the wire under 0xF9: a forward leaf frac off `9 + s_T` of
    /// the optimizer's A17 PubST. A head below the max passes `build_pub_st`,
    /// so only the declared site refuses it; the rest also fail at PubST.
    #[test]
    fn f_scale_refused_at_declared_fracs_on_0xf9() {
        let honest9 = || {
            let (mut s, mut b, o) = honest();
            (s.design, b.design) = (DESIGN_M1_STEP_DECLARED, DESIGN_M1_CHAIN_DECLARED);
            (s, b, o)
        };
        let (s, b, o) = honest9();
        assert_eq!(cross_bind(&s, &b, &o).unwrap(), CROSS_CHECKS, "honest 0xf9 twin");
        type Edit = fn(&mut F8StepStatement, &mut B8Bind, &mut Opt19Facts);
        let cases: [(&str, Edit, Option<&str>); 6] = [
            ("1 Wq head frac under 9 + s_T", |_, b, _| b.leaves[0].wq[2] -= 1, None),
            ("1 Wo head frac 3 under 9 + s_T", |_, b, _| b.leaves[5].wo[0] -= 3, None),
            ("gate frac shifted by +1", |_, b, _| b.leaves[3].gate += 1, Some(NAME_PUB_ST)),
            ("Wk frac shifted by -1", |_, b, _| b.leaves[7].wk[0] -= 1, Some(NAME_PUB_ST)),
            ("w_unemb frac shifted by +1", |_, b, _| b.w_unemb_frac += 1, Some(NAME_PUB_ST)),
            ("optimizer A17 s_T of 1 tensor shifted", |_, _, o| o.pub_st.scales[7] += 1, Some(NAME_PUB_ST)),
        ];
        let (mut n, mut only) = (0, 0);
        for (what, edit, backstop) in cases {
            let (mut s, mut b, mut o) = honest9();
            edit(&mut s, &mut b, &mut o);
            let e = cross_bind(&s, &b, &o).expect_err(what);
            assert_eq!((e.class, e.name), (CLASS_STEP, NAME_DECLARED_FRACS), "{what}: {}", e.line());
            check_words(&e.line());
            match (backstop, cross_bind_without(NAME_DECLARED_FRACS, &s, &b, &o)) {
                (None, Ok(c)) => {
                    assert_eq!(c, CROSS_CHECKS, "{what}");
                    only += 1;
                }
                (Some(name), Err(e2)) => assert_eq!(e2.name, name, "{what}: {}", e2.line()),
                (want, got) => panic!("{what}: mutant without the declared site gave {got:?}, owed {want:?}"),
            }
            n += 1;
        }
        let (s8, mut b8, o8) = honest();
        b8.leaves[0].wq[2] -= 1;
        assert_eq!(cross_bind(&s8, &b8, &o8), Ok(CROSS_CHECKS - 1), "0xf8: the tightened grid admits a head under the max");
        println!("F8_WIRE_DECLARED refused={n} of 6 only_declared_site={only} mutants_accepted={only} cross_checks={CROSS_CHECKS}");
        assert_eq!((n, only), (6, 2));
    }

    #[test]
    fn recipe_diff_line_matches_the_plan_words() {
        let l9 = recipe_diff_line(Some(DESIGN_M1_STEP_DECLARED));
        check_words(&l9);
        let want = [
            "lr=6e-4:MATCH",
            "wd=0.1:MATCH",
            "beta1=0.9:MATCH",
            "beta2=0.95:MATCH",
            "eps=1e-8:MATCH",
            "max_norm=1.0:MATCH",
            "clip_eps=1e-6:MATCH",
            "seq=256:MATCH",
            "weight_fracs=declared_9+s_T(0xf9):MATCH",
            "grads=b3_br14_opt19_only:OPEN(0/342_Br14TieUnits)",
            "rope_grid=fp8_cr:DIFF(K1-8_Q14)",
            "a17_s_T=[-9,126]:DIFF",
        ];
        let n = want.iter().filter(|k| l9.contains(*k)).count();
        assert_eq!(n, want.len(), "{l9}");
        assert!(recipe_diff_line(Some(DESIGN_M1_STEP)).contains("weight_fracs=tightened(0xf8):DIFF"));
        let l0 = recipe_diff_line(None);
        assert!(l0.starts_with("TV_F8_RECIPE_DIFF recipe_diff_words=(lr=") && l0.contains("weight_fracs=per_step"), "{l0}");
        assert_eq!(l9.split_whitespace().filter(|t| t.contains('=')).count(), 1, "1 key for the lint: {l9}");
        println!("{l9}");
        let facts = recipe_fact_line(&f8::NANO_HYPER, &f8::NANO_SHAPE);
        let want = "TV_F8_RECIPE recipe=lr0.0006,b0.9/0.95,wd0.1,eps0.00000001,clip1 S=256 gains=frozen scales=tensor_wide";
        assert_eq!(facts, want);
        let mut clip2 = f8::NANO_HYPER;
        clip2[5] = 2f32.to_bits();
        assert!(recipe_fact_line(&clip2, &f8::NANO_SHAPE).contains(",clip2 "), "the line reads the words");
    }

    #[test]
    fn dataset_part_binds_batch_root_and_slot() {
        let (s, _, _) = honest();
        let other = [0x33; 32];
        let t = tree(&[(5, s.batch_digest), (6, other), (200, [0x44; 32])]);
        let root = t.root();
        let good = opening(&t, 5);
        assert_eq!(verify_dataset_part(&good, &s, &root).unwrap(), 5);
        let relabel = |j: u64| {
            let mut o = t.open(5).unwrap();
            o.slot_idx = j;
            o.encode()
        };
        let forge = |lvl: usize| {
            let mut o = t.open(5).unwrap();
            o.siblings[lvl][7] ^= 0x20;
            o.encode()
        };
        let seq128 = {
            let mut slots = vec![None; dm::N_SLOTS as usize];
            slots[5] = Some(s.batch_digest);
            dm::DatasetTree::build(128, &slots).unwrap()
        };
        let mut cases: Vec<(String, Vec<u8>, [u8; 32])> = vec![
            ("empty part".into(), Vec::new(), root),
            ("wrong H_D".into(), good.clone(), tree(&[(5, s.batch_digest), (7, other)]).root()),
            ("another batch's path".into(), opening(&t, 6), root),
            ("wrong slot_idx 4".into(), relabel(4), root),
            ("wrong slot_idx 7".into(), relabel(7), root),
            ("slot past the tree".into(), relabel(256), root),
            ("a tree of 128-token windows".into(), opening(&seq128, 5), seq128.root()),
            ("trailing byte".into(), [good.clone(), vec![0]].concat(), root),
        ];
        cases.extend((0..usize::from(t.depth())).map(|l| (format!("forged sibling at level {}", l + 1), forge(l), root)));
        let mut n = 0;
        for (what, part, r) in &cases {
            let e = verify_dataset_part(part, &s, r).expect_err(what);
            assert_eq!((e.class, e.name), (CLASS_STEP, NAME_DATASET), "{what}: {}", e.line());
            n += 1;
        }
        assert_eq!(n, 8 + 8);
        assert!(verify_dataset_part(&[], &s, &root).unwrap_err().why.contains("holds no dataset opening"));
    }

    #[test]
    fn pcs_floor_pins_and_hidden_argmax() {
        let want = "v4_hdr_q=342 queries_settled=(t0=189,tt=155,r3=654,r4=809)";
        assert_eq!(pcs_floor_pins(MIN_PCS_QUERIES).unwrap(), want);
        for bad in [0, MIN_PCS_QUERIES - 1, MIN_PCS_QUERIES + 1, 654, 809] {
            assert!(pcs_floor_pins(bad).unwrap_err().contains("owed exactly 342"), "floor {bad}");
        }
        assert!(training_output_ok(0, 0).is_ok());
        for (eos, resp) in [(0, 1), (1, 0), (2, 1)] {
            assert!(training_output_ok(eos, resp).unwrap_err().contains("argmax hidden"), "{eos} {resp}");
        }
    }

    #[test]
    fn echo_parse_and_banners() {
        let line = format!("TV_F8_STEP VERIFIED step=2 seal={} stmt={} batch=00", hex(&[0x5A; 32]), hex(&[0x6B; 32]));
        let e = F8StepEcho::parse(&line).unwrap();
        assert_eq!((e.step, e.seal, e.stmt_digest), (2, [0x5A; 32], [0x6B; 32]));
        assert!(F8StepEcho::parse("TV_F8_STEP REFUSED").is_none());
        assert!(F8StepEcho::parse(&line.replace("seal=5a", "seal=zz")).is_none());
        let (s, _, _) = honest();
        let h = f8::F8HandoffReport { steps: (1, 2), digests: ([1; 32], [2; 32]), link_root: [0xA1; 32], layout_digest: [3; 32], obligations: 6 };
        let mut r = F8ChainReport {
            handoff: h,
            start: [0xA0; 32],
            steps: [e.clone(), e],
            stmt_version: s.stmt_version,
            batch_pins: 2,
            dataset_slots: None,
            ms: 1.0,
        };
        for pinned in [false, true] {
            r.dataset_slots = pinned.then_some([3, 9]);
            let banner = r.banner();
            let n = F8_STEP_OPEN.len() + usize::from(!pinned) + F8_CHAIN_OPEN.len();
            let claim = format!("| claim: closed weights, masked, conditions open ({n}), from a committed start [DEV 0xf4, not of record] |");
            assert!(banner.contains(&claim), "{banner}");
            assert!(banner.contains(&format!("; {n} OR14_out(1) = OR14_in(2)")) && !banner.contains(&format!("; {} ", n + 1)), "{banner}");
            assert_eq!(banner.contains(F8_OPEN_NO_HD), !pinned, "{banner}");
            let ds = if pinned { " dataset_slot_idx=3,9 " } else { " dataset_slot_idx=unpinned " };
            assert!(r.line().contains(" proofs_opened=2/2 ") && r.line().contains(" obligations=6/6 ") && r.line().contains(ds), "{}", r.line());
            check_words(&format!("{banner}\n{}", r.line()));
        }
        assert_eq!((step_open(true).len(), step_open(false).last()), (F8_STEP_OPEN.len(), Some(&F8_OPEN_NO_HD)));
        assert!(!F8_STEP_OPEN.iter().any(|c| c.contains("t = 2") || c.contains("GainFrozen") || c.contains("H_D")));
        check_words(F8_CLOSED);
        assert_eq!(F8Mode::of_build() == F8Mode::Dev, DEV_BUILD);
    }

    #[test]
    fn chain_refuses_before_any_child_on_statement_faults() {
        let (mut s1, _, _) = honest();
        s1.or14_in_root = [0xA0; 32];
        let mut s2 = s1.clone();
        s2.step_index = 2;
        s2.batch_digest = [0x22; 32];
        s2.or14_in_root = s1.or14_out_root;
        s2.or14_out_root = [0xA2; 32];
        s2.mr14_in_root = [0xB1; 32];
        s2.fwd_stmt_digest = [0xC1; 32];
        s2.bwd_stmt_digest = [0xD1; 32];
        let wrap = |s: &F8StepStatement| F8StepArchive { stmt: s.encode(), ..archive() }.encode();
        let ran = std::cell::Cell::new(0u32);
        let runner = |k: u32, b: &[u8], _: Option<[u8; 32]>, _: [u8; 32]| -> Result<F8StepEcho, String> {
            ran.set(ran.get() + 1);
            let (a, seal) = F8StepArchive::decode(b).map_err(|r| r.line())?;
            let d = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?.digest();
            Ok(F8StepEcho { step: k, seal, stmt_digest: d, line: String::new() })
        };
        let (b1, b2) = (wrap(&s1), wrap(&s2));
        let r = verify_f8_m2_chain(&b1, &b2, &[0xA0; 32], Some([0x11; 32]), Some([0x22; 32]), None, &runner);
        if !DEV_BUILD {
            assert_eq!(r.unwrap_err().name, f8::NAME_STMT_BYTE);
            return;
        }
        let r = r.unwrap();
        assert_eq!((ran.get(), r.batch_pins, r.handoff.obligations, r.dataset_slots), (2, 2, 6, None));
        let reg = tree(&[(3, s1.batch_digest), (9, s2.batch_digest)]);
        let root = reg.root();
        let wrap_ds = |s: &F8StepStatement, ds: Vec<u8>| F8StepArchive { stmt: s.encode(), dataset: ds, ..archive() }.encode();
        let (d1, d2) = (wrap_ds(&s1, opening(&reg, 3)), wrap_ds(&s2, opening(&reg, 9)));
        ran.set(0);
        let r = verify_f8_m2_chain(&d1, &d2, &[0xA0; 32], None, None, Some(root), &runner).unwrap();
        assert_eq!((ran.get(), r.dataset_slots, r.open().len()), (2, Some([3, 9]), F8_STEP_OPEN.len() + F8_CHAIN_OPEN.len()));
        let mut forged = reg.open(9).unwrap();
        forged.siblings[4][0] ^= 1;
        let other = tree(&[(3, s1.batch_digest), (9, s2.batch_digest), (10, [0x77; 32])]).root();
        type DsCase<'a> = (&'a str, Vec<u8>, Vec<u8>, [u8; 32]);
        let ds_cases: Vec<DsCase> = vec![
            ("wrong H_D", d1.clone(), d2.clone(), other),
            ("step 2 holds no opening", d1.clone(), wrap_ds(&s2, Vec::new()), root),
            ("step 2 claims step 1's slot", d1.clone(), wrap_ds(&s2, opening(&reg, 3)), root),
            ("step 2 forged sibling", d1.clone(), wrap_ds(&s2, forged.encode()), root),
            ("step 1 at an empty slot", wrap_ds(&s1, { let mut o = reg.open(3).unwrap(); o.slot_idx = 4; o.encode() }), d2.clone(), root),
        ];
        for (what, x1, x2, h_d) in ds_cases {
            ran.set(0);
            let e = verify_f8_m2_chain(&x1, &x2, &[0xA0; 32], None, None, Some(h_d), &runner).expect_err(what);
            assert_eq!((e.name, ran.get()), (NAME_DATASET, 0), "{what}: {}", e.line());
        }
        let b2_dup = wrap(&{
            let mut x = s2.clone();
            x.batch_digest = s1.batch_digest;
            x
        });
        type Case<'a> = (&'a str, Vec<u8>, Vec<u8>, [u8; 32], &'static str);
        let cases: Vec<Case> = vec![
            ("wrong start pin", b1.clone(), b2.clone(), [0xA1; 32], f8::NAME_OR14_LINK),
            ("1 batch for both steps", b1.clone(), b2_dup, [0xA0; 32], f8::NAME_BATCH),
            ("1 step twice", b1.clone(), b1.clone(), [0xA0; 32], f8::NAME_STEP_INDEX),
            ("steps swapped", b2.clone(), b1.clone(), [0xA0; 32], f8::NAME_STEP_INDEX),
            ("step 2 sealed over other bytes", b1.clone(), { let mut x = b2.clone(); let k = x.len() - 40; x[k] ^= 1; x }, [0xA0; 32], NAME_SEAL),
        ];
        for (what, x1, x2, pin, name) in cases {
            ran.set(0);
            let e = verify_f8_m2_chain(&x1, &x2, &pin, None, None, None, &runner).expect_err(what);
            assert_eq!((e.name, ran.get()), (name, 0), "{what}: {}", e.line());
        }
        let liar = |k: u32, _: &[u8], _: Option<[u8; 32]>, _: [u8; 32]| -> Result<F8StepEcho, String> {
            Ok(F8StepEcho { step: k, seal: [0; 32], stmt_digest: [0; 32], line: String::new() })
        };
        assert_eq!(verify_f8_m2_chain(&b1, &b2, &[0xA0; 32], None, None, None, &liar).unwrap_err().name, NAME_ECHO);
    }

    fn tagged(x: u8, t: u32) -> [u8; 32] {
        let mut a = [x; 32];
        a[..4].copy_from_slice(&t.to_le_bytes());
        a
    }

    /// An honest DEV chain of `n` statements from the start `tagged(0xA0, 0)`.
    fn epoch_chain(n: u32) -> Vec<F8StepStatement> {
        let (s, _, _) = honest();
        (1..=n)
            .map(|t| {
                let mut x = s.clone();
                x.step_index = t;
                x.batch_digest = tagged(0x11, t);
                x.or14_in_root = tagged(0xA0, t - 1);
                x.or14_out_root = tagged(0xA0, t);
                x.mr14_in_root = tagged(0xB0, t);
                x.fwd_stmt_digest = tagged(0xC0, t);
                x.bwd_stmt_digest = tagged(0xD0, t);
                x
            })
            .collect()
    }

    #[test]
    fn epoch_binds_every_link_and_refuses_by_name() {
        let start = tagged(0xA0, 0);
        let enc = |ss: &[F8StepStatement]| ss.iter().map(F8StepStatement::encode).collect::<Vec<_>>();
        let ss = epoch_chain(4);
        let bytes = enc(&ss);
        let wrap = |b: &[u8]| F8StepArchive { stmt: b.to_vec(), ..archive() }.encode();
        let ran = std::cell::Cell::new(0u32);
        let runner = |k: u32, b: &[u8], batch: Option<[u8; 32]>, or_in: [u8; 32]| -> Result<F8StepEcho, String> {
            ran.set(ran.get() + 1);
            let (a, seal) = F8StepArchive::decode(b).map_err(|r| r.line())?;
            let s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
            if batch != Some(s.batch_digest) || or_in != s.or14_in_root {
                return Err("the child got other pins".into());
            }
            Ok(F8StepEcho { step: k, seal, stmt_digest: s.digest(), line: format!("TV_F8_STEP VERIFIED step={k}") })
        };
        let none = |_: u32| -> Result<Option<Vec<u8>>, String> { Ok(None) };
        let kept = |t: u32| -> Result<Option<Vec<u8>>, String> { Ok((t == 1 || t == 4).then(|| wrap(&bytes[t as usize - 1]))) };
        let r = verify_f8_epoch(&bytes, &start, None, &kept, &runner);
        if !DEV_BUILD {
            let e = r.unwrap_err();
            assert_eq!((e.class, e.name, ran.get()), (CLASS_STEP, NAME_STMT, 0), "{}", e.line());
            assert!(e.why.starts_with("step 1: statement byte 0xf4 is DEV"), "{}", e.line());
            return;
        }
        let r = r.unwrap();
        assert_eq!((ran.get(), r.links, r.obligations, r.opened.len()), (2, 3, 18, 2));
        assert_eq!((r.last_or14_out, r.epoch_digest), (tagged(0xA0, 4), epoch_digest(&ss)));
        let n = F8_STEP_OPEN.len() + 4;
        let claim = format!("| claim: closed weights, masked, conditions open ({n}), from a committed start [DEV 0xf4, not of record] |");
        assert!(r.banner().contains(&claim), "{}", r.banner());
        assert!(r.banner().contains("log2 4 = 2.00 bits") && r.banner().contains("2 of 4 step proofs are not opened"), "{}", r.banner());
        assert!(r.banner().contains(F8_OPEN_NO_HD), "{}", r.banner());
        assert!(r.line().contains(" proofs_opened=2/4 opened_steps=[1,4] ") && r.line().contains(" obligations=18/18 "), "{}", r.line());
        assert!(r.line().contains(" dataset=unpinned "), "{}", r.line());
        check_words(&format!("{}\n{}", r.banner(), r.line()));
        let all = |t: u32| -> Result<Option<Vec<u8>>, String> { Ok(Some(wrap(&bytes[t as usize - 1]))) };
        ran.set(0);
        let r = verify_f8_epoch(&bytes, &start, None, &all, &runner).unwrap();
        assert_eq!((ran.get(), r.open().len()), (4, F8_STEP_OPEN.len() + 3));
        let one = verify_f8_epoch(&bytes[..1], &start, None, &none, &runner).unwrap();
        assert_eq!((one.links, one.obligations, one.open().len()), (0, 0, F8_STEP_OPEN.len() + 2));
        let reg = tree(&(1..=4u32).map(|t| (u64::from(10 + t), ss[t as usize - 1].batch_digest)).collect::<Vec<_>>());
        let root = reg.root();
        let wrap_ds = |t: u32, ds: Vec<u8>| F8StepArchive { stmt: bytes[t as usize - 1].clone(), dataset: ds, ..archive() }.encode();
        let all_ds = |t: u32| -> Result<Option<Vec<u8>>, String> { Ok(Some(wrap_ds(t, opening(&reg, u64::from(10 + t))))) };
        ran.set(0);
        let r = verify_f8_epoch(&bytes, &start, Some(root), &all_ds, &runner).unwrap();
        assert_eq!((ran.get(), r.slots.clone(), r.open().len()), (4, vec![11, 12, 13, 14], F8_STEP_OPEN.len() + 2));
        assert!(r.line().contains(" dataset=slots_distinct=4/4 ") && !r.banner().contains(F8_OPEN_NO_HD), "{}", r.line());
        let kept_ds = |t: u32| -> Result<Option<Vec<u8>>, String> { Ok((t == 1 || t == 4).then(|| wrap_ds(t, opening(&reg, u64::from(10 + t))))) };
        let r = verify_f8_epoch(&bytes, &start, Some(root), &kept_ds, &runner).unwrap();
        assert_eq!((r.slots.clone(), r.open().len()), (vec![11, 14], F8_STEP_OPEN.len() + 3));
        assert!(r.banner().contains("alone (their batch digests not opened against H_D), and"), "{}", r.banner());
        let ds_none_3 = |t: u32| -> Result<Option<Vec<u8>>, String> {
            Ok(Some(wrap_ds(t, if t == 3 { Vec::new() } else { opening(&reg, u64::from(10 + t)) })))
        };
        let ds_slot_of_1 = |t: u32| -> Result<Option<Vec<u8>>, String> {
            let j = if t == 2 { 11 } else { u64::from(10 + t) };
            Ok(Some(wrap_ds(t, opening(&reg, j))))
        };
        let empty_root = tree(&[]).root();
        let ho = f8::F8Class::Handoff.name();
        type Edit = fn(&mut Vec<F8StepStatement>);
        let edits: [(&str, Edit, &str, &str); 7] = [
            ("link 2->3 broken", |v| v[2].or14_in_root = tagged(0xEE, 2), ho, f8::NAME_OR14_LINK),
            ("step index gap", |v| v[2].step_index = 4, CLASS_EPOCH, f8::NAME_STEP_INDEX),
            ("steps 1 and 3 share 1 batch", |v| v[2].batch_digest = v[0].batch_digest, CLASS_EPOCH, f8::NAME_BATCH),
            ("steps 2 and 3 share 1 batch", |v| v[2].batch_digest = v[1].batch_digest, ho, f8::NAME_BATCH),
            ("OR14_out(4) = the start", |v| v[3].or14_out_root = v[0].or14_in_root, CLASS_EPOCH, NAME_REPEAT),
            ("MR14_in(4) = MR14_in(1)", |v| v[3].mr14_in_root = v[0].mr14_in_root, CLASS_EPOCH, NAME_REPEAT),
            ("MR14_in(3) = MR14_in(2)", |v| v[2].mr14_in_root = v[1].mr14_in_root, ho, f8::NAME_OR14_LINK),
        ];
        let mut n_cases = 0;
        for (what, edit, class, name) in edits {
            let mut v = epoch_chain(4);
            edit(&mut v);
            ran.set(0);
            let e = verify_f8_epoch(&enc(&v), &start, None, &all, &runner).expect_err(what);
            assert_eq!((e.class, e.name, ran.get()), (class, name, 0), "{what}: {}", e.line());
            n_cases += 1;
        }
        let mut short = bytes.clone();
        short[2].pop();
        let src_bad_seal = |t: u32| -> Result<Option<Vec<u8>>, String> {
            let mut x = wrap(&bytes[t as usize - 1]);
            let k = x.len() - 40;
            x[k] ^= 1;
            Ok(Some(x))
        };
        let src_swapped = |t: u32| -> Result<Option<Vec<u8>>, String> { Ok((t == 4).then(|| wrap(&bytes[2]))) };
        let src_err = |_: u32| -> Result<Option<Vec<u8>>, String> { Err("read failed".into()) };
        let liar = |k: u32, _: &[u8], _: Option<[u8; 32]>, _: [u8; 32]| -> Result<F8StepEcho, String> {
            Ok(F8StepEcho { step: k, seal: [0; 32], stmt_digest: [0; 32], line: String::new() })
        };
        let fails = |_: u32, _: &[u8], _: Option<[u8; 32]>, _: [u8; 32]| -> Result<F8StepEcho, String> { Err("exit 1".into()) };
        type Run<'a> = (&'a str, StepRes<F8EpochReport>, &'static str);
        let runs: Vec<Run> = vec![
            ("zero steps", verify_f8_epoch(&[], &start, None, &all, &runner), NAME_EPOCH_LEN),
            ("wrong start pin", verify_f8_epoch(&bytes, &tagged(0xA0, 1), None, &all, &runner), f8::NAME_OR14_LINK),
            ("a 328-byte statement", verify_f8_epoch(&short, &start, None, &all, &runner), NAME_EPOCH_STMT),
            ("step 4 archive holds step 3", verify_f8_epoch(&bytes, &start, None, &src_swapped, &runner), NAME_EPOCH_ARCHIVE),
            ("archive seal broken", verify_f8_epoch(&bytes, &start, None, &src_bad_seal, &runner), NAME_SEAL),
            ("archive read fails", verify_f8_epoch(&bytes, &start, None, &src_err, &runner), NAME_EPOCH_ARCHIVE),
            ("child echoes other bytes", verify_f8_epoch(&bytes, &start, None, &all, &liar), NAME_ECHO),
            ("child refuses", verify_f8_epoch(&bytes, &start, None, &all, &fails), NAME_RUNNER),
            ("wrong H_D", verify_f8_epoch(&bytes, &start, Some(empty_root), &all_ds, &runner), NAME_DATASET),
            ("archives open another tree", verify_f8_epoch(&bytes, &start, Some(root), &all, &runner), NAME_DATASET),
            ("step 3 holds no opening", verify_f8_epoch(&bytes, &start, Some(root), &ds_none_3, &runner), NAME_DATASET),
            ("step 2 claims step 1's slot", verify_f8_epoch(&bytes, &start, Some(root), &ds_slot_of_1, &runner), NAME_DATASET),
        ];
        for (what, r, name) in runs {
            let e = r.expect_err(what);
            assert_eq!(e.name, name, "{what}: {}", e.line());
            n_cases += 1;
        }
        assert_eq!(n_cases, 19);
    }
}
