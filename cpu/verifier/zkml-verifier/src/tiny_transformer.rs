//! Public metadata and bounded canonical wire for the frozen tiny transformer.
//!
//! This is a data-only statement, not a proof or a proof verifier. `validate`
//! checks the architecture, public profile, security declarations and commitment
//! metadata. It does not establish any forward, backward, optimizer or native
//! execution relation, verify openings, or establish aggregate soundness. The
//! reduction must independently approve the artifact manifest and plan digests.
//!
//! The only disclosure mode is a development fixture: its seeds and training
//! data are known publicly. Hiding commitments do not turn that fixture into a
//! claim that its inputs or parameters are secret. Architecture is public.
use crate::private_training::Root;
use crate::wire::{self, Reader, WireError};
use std::collections::HashSet;

pub type Error = WireError;
pub const MAGIC: &[u8; 8] = b"CPULTF01";
pub const BOUNDARY_COUNT: usize = 35;
pub const PARAMETER_WORDS: usize = 792;
pub const PARAMETER_TENSORS: usize = 12;
pub const FP8_MODULES: usize = 8;
pub const FP8_STATE_WORDS: usize = 3075;
pub const PCS_QUERIES: usize = 896;
pub const MAX_NATIVE_OPENINGS: usize = 5;
pub const MIN_VARIABLES: usize = 15;
/// SHA-256 of the normalized public tiny_transformer/CPU_REFERENCE.json file.
/// PUBLIC_PROFILE_PROVENANCE.json retains its recorded capture identity.
pub const PROFILE_DIGEST: [u8; 32] = [
    0x9d, 0x0a, 0x95, 0xd8, 0x74, 0x5d, 0x6f, 0x97, 0x9c, 0x4f, 0x98, 0x25, 0xfc, 0xa8, 0xf6, 0xca,
    0x5c, 0xdc, 0xca, 0x00, 0x07, 0x85, 0x3b, 0x36, 0x0e, 0xe4, 0xf5, 0x5e, 0x0c, 0xe3, 0xa6, 0xb9,
];
/// SHA-256 of the canonical optimized CPU HLO fixed by this statement version.
pub const OPTIMIZED_HLO_DIGEST: [u8; 32] = [
    0x12, 0x55, 0x52, 0x11, 0x9c, 0x0d, 0x15, 0x44, 0xa2, 0x56, 0x9e, 0x7c, 0x14, 0xde, 0x5f, 0xc7,
    0xdd, 0x2b, 0xec, 0x04, 0xc4, 0xd5, 0x40, 0xdc, 0x7f, 0x77, 0x0e, 0x85, 0x85, 0xcb, 0xe9, 0x77,
];
/// SHA-256 of the carried CPU approval artifact, including native source,
/// compiler-provenance normalization, two-step capture and harness identities.
pub const CARRIED_PROFILE_DIGEST: [u8; 32] = [
    0xbd, 0x83, 0x0f, 0x4a, 0x0e, 0x24, 0x0c, 0x1e, 0x55, 0x7c, 0x2c, 0xa5, 0xb8, 0x87, 0x60, 0x9f,
    0x02, 0xd9, 0xdd, 0x13, 0x58, 0x54, 0x57, 0xd8, 0xca, 0x52, 0xd9, 0x30, 0xc6, 0xb2, 0x01, 0x74,
];
pub const CARRIED_OPTIMIZED_HLO_DIGEST: [u8; 32] = [
    0x34, 0xbe, 0xfa, 0x83, 0xf1, 0xdd, 0x14, 0x25, 0x3f, 0x13, 0xbe, 0xe7, 0xf1, 0xb8, 0xe0, 0x6c,
    0x68, 0x10, 0x23, 0xf5, 0x7f, 0x03, 0x60, 0x61, 0x60, 0x40, 0x6f, 0x2a, 0xd8, 0xb5, 0x96, 0x2a,
];
const ARCHITECTURE_BYTES: usize = 10 * 8 + 2;
const SECURITY_BYTES: usize = 3 * 8;
const BOUNDARY_BYTES: usize = 2 + 1 + 8 + 8 + 1 + 32;
/// Exact size of the fixed v1 wire; hostile inputs cannot select allocation sizes.
pub const MAX_STATEMENT_BYTES: usize =
    8 + 5 * 32 + ARCHITECTURE_BYTES + SECURITY_BYTES + 1 + 8 + BOUNDARY_COUNT * BOUNDARY_BYTES;

/// Public L1/S4/D8/FF16/V8, batch one, H1/KV1, untied architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Architecture {
    pub layers: usize,
    pub sequence_length: usize,
    pub model_width: usize,
    pub feed_forward_width: usize,
    pub vocabulary_size: usize,
    pub batch_size: usize,
    pub attention_heads: usize,
    pub key_value_heads: usize,
    pub parameter_words: usize,
    pub parameter_tensors: usize,
    pub tied_embeddings: bool,
    pub architecture_public: bool,
}
impl Default for Architecture {
    fn default() -> Self {
        Self {
            layers: 1,
            sequence_length: 4,
            model_width: 8,
            feed_forward_width: 16,
            vocabulary_size: 8,
            batch_size: 1,
            attention_heads: 1,
            key_value_heads: 1,
            parameter_words: PARAMETER_WORDS,
            parameter_tensors: PARAMETER_TENSORS,
            tied_embeddings: false,
            architecture_public: true,
        }
    }
}
impl Architecture {
    pub fn validate(&self) -> Result<(), Error> {
        if self != &Self::default() {
            return Err(Error::NonCanonical);
        }
        Ok(())
    }
    fn put(&self, out: &mut Vec<u8>) {
        for n in [
            self.layers,
            self.sequence_length,
            self.model_width,
            self.feed_forward_width,
            self.vocabulary_size,
            self.batch_size,
            self.attention_heads,
            self.key_value_heads,
            self.parameter_words,
            self.parameter_tensors,
        ] {
            wire::put_usize(out, n);
        }
        wire::put_bool(out, self.tied_embeddings);
        wire::put_bool(out, self.architecture_public);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, Error> {
        Ok(Self {
            layers: r.usize()?,
            sequence_length: r.usize()?,
            model_width: r.usize()?,
            feed_forward_width: r.usize()?,
            vocabulary_size: r.usize()?,
            batch_size: r.usize()?,
            attention_heads: r.usize()?,
            key_value_heads: r.usize()?,
            parameter_words: r.usize()?,
            parameter_tensors: r.usize()?,
            tied_embeddings: r.bool()?,
            architecture_public: r.bool()?,
        })
    }
}

/// Fixed training PCS declarations, not a computation of aggregate security.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityPolicy {
    pub pcs_queries: usize,
    pub max_native_openings: usize,
    pub min_variables: usize,
}
impl Default for SecurityPolicy {
    fn default() -> Self {
        Self {
            pcs_queries: PCS_QUERIES,
            max_native_openings: MAX_NATIVE_OPENINGS,
            min_variables: MIN_VARIABLES,
        }
    }
}
impl SecurityPolicy {
    pub fn validate(&self) -> Result<(), Error> {
        if self != &Self::default() {
            return Err(Error::NonCanonical);
        }
        Ok(())
    }
    fn put(&self, out: &mut Vec<u8>) {
        for n in [
            self.pcs_queries,
            self.max_native_openings,
            self.min_variables,
        ] {
            wire::put_usize(out, n);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, Error> {
        Ok(Self {
            pcs_queries: r.usize()?,
            max_native_openings: r.usize()?,
            min_variables: r.usize()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disclosure {
    /// Publicly known seeds and data; no secrecy claim for this fixture.
    DevelopmentFixture,
}

/// Encoding of committed logical words; floats are bit encodings, not field values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    Fp32Bits,
    Bf16Bits,
    E4m3fn,
    E5m2,
    I32Bits,
    U32Bits,
}
impl Encoding {
    fn tag(self) -> u8 {
        match self {
            Self::Fp32Bits => 0,
            Self::Bf16Bits => 1,
            Self::E4m3fn => 2,
            Self::E5m2 => 3,
            Self::I32Bits => 4,
            Self::U32Bits => 5,
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, Error> {
        match r.u8()? {
            0 => Ok(Self::Fp32Bits),
            1 => Ok(Self::Bf16Bits),
            2 => Ok(Self::E4m3fn),
            3 => Ok(Self::E5m2),
            4 => Ok(Self::I32Bits),
            5 => Ok(Self::U32Bits),
            _ => Err(Error::BadTag),
        }
    }
}

/// Distinct physical commitments, including three internal composition joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Tokens,
    InitialMasters,
    InitialAdamM,
    InitialAdamV,
    InitialCounters,
    InitialLearningRate,
    InitialTrainingKey,
    InitialFp8State(u8),
    Loss,
    RawParameterGradients,
    RawFp8Overwrite(u8),
    UpdatedMasters,
    NextAdamM,
    NextAdamV,
    NextCounters,
    NextLearningRate,
    Updates,
    NextTrainingKey,
    Labels,
    GradientNorm,
    ClippedGradients,
}
impl Role {
    fn put(self, out: &mut Vec<u8>) {
        let (tag, module) = match self {
            Self::Tokens => (0, 0),
            Self::InitialMasters => (1, 0),
            Self::InitialAdamM => (2, 0),
            Self::InitialAdamV => (3, 0),
            Self::InitialCounters => (4, 0),
            Self::InitialLearningRate => (5, 0),
            Self::InitialTrainingKey => (6, 0),
            Self::InitialFp8State(m) => (7, m),
            Self::Loss => (8, 0),
            Self::RawParameterGradients => (9, 0),
            Self::RawFp8Overwrite(m) => (10, m),
            Self::UpdatedMasters => (11, 0),
            Self::NextAdamM => (12, 0),
            Self::NextAdamV => (13, 0),
            Self::NextCounters => (14, 0),
            Self::NextLearningRate => (15, 0),
            Self::Updates => (16, 0),
            Self::NextTrainingKey => (17, 0),
            Self::Labels => (18, 0),
            Self::GradientNorm => (19, 0),
            Self::ClippedGradients => (20, 0),
        };
        out.extend_from_slice(&[tag, module]);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, Error> {
        let tag = r.u8()?;
        let module = r.u8()?;
        if matches!(tag, 7 | 10) {
            if usize::from(module) >= FP8_MODULES {
                return Err(Error::BadTag);
            }
            return Ok(if tag == 7 {
                Self::InitialFp8State(module)
            } else {
                Self::RawFp8Overwrite(module)
            });
        }
        if module != 0 {
            return Err(Error::NonCanonical);
        }
        match tag {
            0 => Ok(Self::Tokens),
            1 => Ok(Self::InitialMasters),
            2 => Ok(Self::InitialAdamM),
            3 => Ok(Self::InitialAdamV),
            4 => Ok(Self::InitialCounters),
            5 => Ok(Self::InitialLearningRate),
            6 => Ok(Self::InitialTrainingKey),
            8 => Ok(Self::Loss),
            9 => Ok(Self::RawParameterGradients),
            11 => Ok(Self::UpdatedMasters),
            12 => Ok(Self::NextAdamM),
            13 => Ok(Self::NextAdamV),
            14 => Ok(Self::NextCounters),
            15 => Ok(Self::NextLearningRate),
            16 => Ok(Self::Updates),
            17 => Ok(Self::NextTrainingKey),
            18 => Ok(Self::Labels),
            19 => Ok(Self::GradientNorm),
            20 => Ok(Self::ClippedGradients),
            _ => Err(Error::BadTag),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleSpec {
    pub role: Role,
    pub encoding: Encoding,
    pub words: usize,
}
/// Fixed wire/composition order: 32 native boundary roots, then labels, norm, clips.
pub fn role_specs() -> Vec<RoleSpec> {
    use Encoding::{Fp32Bits as F, I32Bits as I, U32Bits as U};
    use Role::*;
    let mut roles = Vec::with_capacity(BOUNDARY_COUNT);
    let mut add = |role, encoding, words| {
        roles.push(RoleSpec {
            role,
            encoding,
            words,
        })
    };
    add(Tokens, I, 4);
    for role in [InitialMasters, InitialAdamM, InitialAdamV] {
        add(role, F, PARAMETER_WORDS);
    }
    add(InitialCounters, I, 3);
    add(InitialLearningRate, F, 1);
    add(InitialTrainingKey, U, 2);
    for m in 0..FP8_MODULES {
        add(InitialFp8State(m as u8), F, FP8_STATE_WORDS);
    }
    add(Loss, F, 1);
    add(RawParameterGradients, F, PARAMETER_WORDS);
    for m in 0..FP8_MODULES {
        add(RawFp8Overwrite(m as u8), F, FP8_STATE_WORDS);
    }
    for role in [UpdatedMasters, NextAdamM, NextAdamV] {
        add(role, F, PARAMETER_WORDS);
    }
    add(NextCounters, I, 3);
    add(NextLearningRate, F, 1);
    add(Updates, F, PARAMETER_WORDS);
    add(NextTrainingKey, U, 2);
    add(Labels, I, 4);
    add(GradientNorm, F, 1);
    add(ClippedGradients, F, PARAMETER_WORDS);
    roles
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub role: Role,
    pub encoding: Encoding,
    /// Logical words, independently bound from padded native commitment geometry.
    pub words: usize,
    pub root: Root,
}

/// Owned public data only. Successful parsing or validation is not proof acceptance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub profile: [u8; 32],
    pub optimized_hlo: [u8; 32],
    pub native_artifacts: [u8; 32],
    pub plan: [u8; 32],
    pub run: [u8; 32],
    pub architecture: Architecture,
    pub security: SecurityPolicy,
    pub disclosure: Disclosure,
    pub boundaries: Vec<Boundary>,
}
impl Statement {
    pub fn new(
        native_artifacts: [u8; 32],
        plan: [u8; 32],
        run: [u8; 32],
        boundaries: Vec<Boundary>,
    ) -> Result<Self, Error> {
        let value = Self {
            profile: PROFILE_DIGEST,
            optimized_hlo: OPTIMIZED_HLO_DIGEST,
            native_artifacts,
            plan,
            run,
            architecture: Architecture::default(),
            security: SecurityPolicy::default(),
            disclosure: Disclosure::DevelopmentFixture,
            boundaries,
        };
        value.validate()?;
        Ok(value)
    }
    /// Structural metadata checks only; callers must separately verify all proof relations.
    pub fn validate(&self) -> Result<(), Error> {
        self.architecture.validate()?;
        self.security.validate()?;
        let approved_numerics = (self.profile == PROFILE_DIGEST
            && self.optimized_hlo == OPTIMIZED_HLO_DIGEST)
            || (self.profile == CARRIED_PROFILE_DIGEST
                && self.optimized_hlo == CARRIED_OPTIMIZED_HLO_DIGEST);
        if !approved_numerics
            || self.native_artifacts == [0; 32]
            || self.plan == [0; 32]
            || self.run == [0; 32]
            || self.boundaries.len() != BOUNDARY_COUNT
        {
            return Err(Error::NonCanonical);
        }
        let mut seen = HashSet::with_capacity(BOUNDARY_COUNT);
        for (boundary, spec) in self.boundaries.iter().zip(role_specs()) {
            if boundary.role != spec.role
                || boundary.encoding != spec.encoding
                || boundary.words != spec.words
                || boundary.root.variables != MIN_VARIABLES
                || !boundary.root.hide
                || boundary.root.root == [0; 32]
                || !seen.insert(boundary.root.root)
            {
                return Err(Error::NonCanonical);
            }
        }
        Ok(())
    }
    /// Canonical field encoding; validate separately before treating metadata as admissible.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MAX_STATEMENT_BYTES);
        out.extend_from_slice(MAGIC);
        for digest in [
            &self.profile,
            &self.optimized_hlo,
            &self.native_artifacts,
            &self.plan,
            &self.run,
        ] {
            wire::put_arr32(&mut out, digest);
        }
        self.architecture.put(&mut out);
        self.security.put(&mut out);
        out.push(match self.disclosure {
            Disclosure::DevelopmentFixture => 0,
        });
        wire::put_len(&mut out, self.boundaries.len());
        for boundary in &self.boundaries {
            boundary.role.put(&mut out);
            out.push(boundary.encoding.tag());
            wire::put_usize(&mut out, boundary.words);
            wire::put_usize(&mut out, boundary.root.variables);
            wire::put_bool(&mut out, boundary.root.hide);
            wire::put_arr32(&mut out, &boundary.root.root);
        }
        out
    }
    /// Bounded canonical parser. Success establishes metadata shape, never a proof.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > MAX_STATEMENT_BYTES {
            return Err(Error::BadLength);
        }
        let mut r = Reader::new(bytes);
        if r.take(8)? != MAGIC {
            return Err(Error::BadFraming);
        }
        let profile = r.arr32()?;
        let optimized_hlo = r.arr32()?;
        let native_artifacts = r.arr32()?;
        let plan = r.arr32()?;
        let run = r.arr32()?;
        let architecture = Architecture::get(&mut r)?;
        let security = SecurityPolicy::get(&mut r)?;
        let disclosure = match r.u8()? {
            0 => Disclosure::DevelopmentFixture,
            _ => return Err(Error::BadTag),
        };
        if r.read_len()? != BOUNDARY_COUNT {
            return Err(Error::BadLength);
        }
        // Fixed capacity only, never the untrusted length prefix.
        let mut boundaries = Vec::with_capacity(BOUNDARY_COUNT);
        for _ in 0..BOUNDARY_COUNT {
            boundaries.push(Boundary {
                role: Role::get(&mut r)?,
                encoding: Encoding::get(&mut r)?,
                words: r.usize()?,
                root: Root {
                    variables: r.usize()?,
                    hide: r.bool()?,
                    root: r.arr32()?,
                },
            });
        }
        r.finish()?;
        let value = Self {
            profile,
            optimized_hlo,
            native_artifacts,
            plan,
            run,
            architecture,
            security,
            disclosure,
            boundaries,
        };
        value.validate()?;
        Ok(value)
    }
}
