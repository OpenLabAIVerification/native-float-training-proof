//! Public data and canonical wire for the full private CPU training statement.
//!
//! This dependency-free boundary enumerates every public field of the existing
//! `PFHSTS01` format. It checks framing, bounded shapes, hiding declarations,
//! profile domains and equality of shared public fields. It does not check a
//! proof, recompute SHA-256 recipe/profile/context digests, rebuild arithmetic
//! circuits or price aggregate soundness. Those checks belong to the reduction.
//! The wire version fixes the security constants below; they are not additional
//! prover-selected fields and this module adds no bytes to existing transcripts.
use crate::wire::{self, Reader, WireError};
use std::collections::HashSet;

/// Fixed query count for this version's native private PCS.
pub const PCS_QUERIES: usize = 896;
pub const QUERIES: usize = PCS_QUERIES;
pub const MIN_VARIABLES: usize = 15;
pub const MAX_VARIABLES: usize = 23;
pub const MAX_NATIVE_OPENINGS: usize = 5;
/// Minimum for the component code check; not an aggregate security claim.
pub const NATIVE_MIN_SOUNDNESS_BITS: usize = 100;
pub const MAX_ROOTS: usize = 32;
pub const MAX_CONTEXT: usize = 4096;
pub const MASK_NONCE_BYTES: usize = 16;
pub const ANCHOR_COUNT: usize = 352;
pub const PARAMETER_COUNT: usize = 116;
pub const TENSOR_COUNT: usize = 11;
pub const FORWARD_ROOTS: usize = 24;
pub const CONVERSION_PARTS: usize = 2;
pub const MAX_FP32_OPS_PER_PACKET: usize = 160;
pub const PARTS_PER_JOIN: usize = MAX_ROOTS - 1;
pub const MAX_BACKWARD_PARTS: usize = PARTS_PER_JOIN * (MAX_NATIVE_OPENINGS - 2);
pub const OPTIMIZER_STATE_WORDS: usize = 22;
pub const OPTIMIZER_BATCHES: usize = 16;
pub const OPTIMIZER_INPUTS: usize = 3;
pub const OPTIMIZER_OUTPUTS: usize = 9;
pub const TENSOR_LENGTHS: [usize; TENSOR_COUNT] = [16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4];
pub const TENSOR_NAMES: [&str; TENSOR_COUNT] = [
    "embedding",
    "wq",
    "wo",
    "wk",
    "wv",
    "wgate",
    "wup",
    "wdown",
    "norm-attention-gain",
    "norm-mlp-gain",
    "norm-head-gain",
];
pub const STEP_MAX_CONTEXT: usize = 128;
pub const BACKWARD_MAX_CONTEXT: usize = 1024;
pub const SCOPE_MAX_CONTEXT: usize = 128;
pub const MAX_SCOPE_BYTES: usize = 512;
pub const STEP_MAX_STATEMENT_BYTES: usize = 4096;
pub const NUMERIC_STEP_MAX_STATEMENT_BYTES: usize = STEP_MAX_STATEMENT_BYTES + 128;
pub const BACKWARD_MAX_STATEMENT_BYTES: usize =
    STEP_MAX_STATEMENT_BYTES + BACKWARD_MAX_CONTEXT + (MAX_BACKWARD_PARTS + 14) * 41 + 256;
pub const OPTIMIZER_MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_STATEMENT_BYTES: usize = 2 * NUMERIC_STEP_MAX_STATEMENT_BYTES
    + 2 * BACKWARD_MAX_STATEMENT_BYTES
    + OPTIMIZER_MAX_STATEMENT_BYTES
    + MAX_SCOPE_BYTES
    + 128;
pub const VERSION: &[u8] = b"FULL-PRIVATE-CPU-TRAINING-FP32-BACKWARD-ADAMW-116-v1\0";
pub const LEARNING_RATE_POLICY_DOMAIN: &[u8] = b"ADAMW-PRIVATE-LEARNING-RATE-POLICY-v1\0";
const ROOT_BYTES: usize = 41;

/// An entire public native commitment: geometry, hiding declaration and digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    pub variables: usize,
    pub hide: bool,
    pub root: [u8; 32],
}
impl Root {
    /// The supported native range. Components below additionally require the
    /// minimum geometry, as in the existing full training protocol.
    pub fn validate(&self) -> Result<(), WireError> {
        if !(MIN_VARIABLES..=MAX_VARIABLES).contains(&self.variables) || !self.hide {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    fn minimum(&self) -> Result<(), WireError> {
        self.validate()?;
        if self.variables != MIN_VARIABLES {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    fn put(&self, out: &mut Vec<u8>) {
        wire::put_usize(out, self.variables);
        wire::put_bool(out, self.hide);
        wire::put_arr32(out, &self.root);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let value = Self {
            variables: r.usize()?,
            hide: r.bool()?,
            root: r.arr32()?,
        };
        value.minimum()?;
        Ok(value)
    }
}

/// Inclusive positive finite binary32 encoding bounds, in update order.
/// Construction enforces `0 < minimum <= maximum <= 1` for both updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearningRatePolicy {
    bounds: [[u32; 2]; 2],
}
impl LearningRatePolicy {
    pub fn new(bounds: [[u32; 2]; 2]) -> Result<Self, WireError> {
        if bounds
            .iter()
            .any(|[lo, hi]| *lo == 0 || lo > hi || *hi > 0x3f80_0000)
        {
            return Err(WireError::NonCanonical);
        }
        Ok(Self { bounds })
    }
    pub fn bounds(&self) -> [[u32; 2]; 2] {
        self.bounds
    }
    /// Exactly the existing policy preimage, without hashing it here.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = LEARNING_RATE_POLICY_DOMAIN.to_vec();
        self.put(&mut out);
        out
    }
    fn put(&self, out: &mut Vec<u8>) {
        for word in self.bounds.into_iter().flatten() {
            wire::put_u32(out, word);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Self::new([[r.u32()?, r.u32()?], [r.u32()?, r.u32()?]])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelRule {
    RowAligned,
    ShiftedNextToken,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionProfile {
    pub n1_frac: u32,
    pub rope_out_frac: u32,
    pub v_pre_frac: u32,
    pub requant_frac: u32,
    pub attn_frac: u32,
    pub head_domain: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlpProfile {
    pub gate_frac: u32,
    pub h_frac: u32,
    pub x2_frac: u32,
    pub out_frac: u32,
    pub x3_frac: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormProfile {
    pub n_col: usize,
    pub in_frac: u32,
    pub r_frac: u32,
    pub eps_magnitude: u64,
    pub accuracy_bits: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbabilityProfile {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}
/// All serialized profile knobs. The format fixes S4/D4/F2/V4, RoPE
/// llama(2,2,0) with theta 10000 and FP8 tables, and private MLP h scales with
/// h_operand_frac=0, h_block=8, no block-frac entries, and out_shift=0.
/// One tag determines whether all three normalization gains are trainable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepProfile {
    pub trainable_gains: bool,
    pub attention: AttentionProfile,
    pub mlp: MlpProfile,
    pub norms: [NormProfile; 3],
    pub probability: ProbabilityProfile,
    pub label_rule: LabelRule,
}
impl StepProfile {
    /// Public metadata domains only; witness value predicates remain proved by
    /// their existing arithmetic circuits.
    pub fn validate(&self) -> Result<(), WireError> {
        let a = &self.attention;
        if [
            a.n1_frac,
            a.rope_out_frac,
            a.v_pre_frac,
            a.requant_frac,
            a.attn_frac,
        ]
        .iter()
        .any(|&n| n > 40)
            || (!a.head_domain && a.requant_frac != a.attn_frac)
            || (a.head_domain && a.attn_frac < a.requant_frac)
        {
            return Err(WireError::NonCanonical);
        }
        let m = &self.mlp;
        if [m.gate_frac, m.h_frac, m.x2_frac, m.out_frac, m.x3_frac]
            .iter().any(|&n| n > 60)
            // Every private adaptive scale candidate must fit the existing
            // BF16 cast profile. Its largest target frac is h_frac+out_frac.
            || u64::from(m.h_frac) + u64::from(m.out_frac) > 62
        {
            return Err(WireError::NonCanonical);
        }
        for n in &self.norms {
            // n_col=2, ms_frac=2*in_frac+2, and the Goldilocks mean-square
            // magnitude budget is ms_frac+13 <= 62. Check before arithmetic.
            if n.n_col != 2
                || n.in_frac > 23
                || n.r_frac > 62
                || n.eps_magnitude != 1
                || n.accuracy_bits < 8
                || n.r_frac + n.in_frac > 62
            {
                return Err(WireError::NonCanonical);
            }
        }
        let p = &self.probability;
        if p.digit_bits != 8
            || !(4..=7).contains(&p.num_digits)
            || p.frac_bits > 60
            || p.out_frac_bits != 30
        {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    fn full(&self) -> Result<(), WireError> {
        self.validate()?;
        if !self.trainable_gains || self.label_rule != LabelRule::ShiftedNextToken {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(if self.trainable_gains {
            b"PSTEPS04"
        } else {
            b"PSTEPS03"
        });
        let a = &self.attention;
        for n in [
            a.n1_frac,
            a.rope_out_frac,
            a.v_pre_frac,
            a.requant_frac,
            a.attn_frac,
        ] {
            wire::put_usize(out, n as usize);
        }
        wire::put_bool(out, a.head_domain);
        let m = &self.mlp;
        for n in [m.gate_frac, m.h_frac, m.x2_frac, m.out_frac, m.x3_frac] {
            wire::put_usize(out, n as usize);
        }
        for n in &self.norms {
            wire::put_usize(out, n.n_col);
            wire::put_usize(out, n.in_frac as usize);
            wire::put_usize(out, n.r_frac as usize);
            wire::put_u64(out, n.eps_magnitude);
            wire::put_usize(out, n.accuracy_bits as usize);
        }
        let p = &self.probability;
        for n in [p.digit_bits, p.num_digits, p.frac_bits, p.out_frac_bits] {
            wire::put_usize(out, n as usize);
        }
        out.push(match self.label_rule {
            LabelRule::RowAligned => 0,
            LabelRule::ShiftedNextToken => 1,
        });
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let trainable_gains = match r.take(8)? {
            b"PSTEPS03" => false,
            b"PSTEPS04" => true,
            _ => return Err(WireError::BadFraming),
        };
        let attention = AttentionProfile {
            n1_frac: small(r)?,
            rope_out_frac: small(r)?,
            v_pre_frac: small(r)?,
            requant_frac: small(r)?,
            attn_frac: small(r)?,
            head_domain: r.bool()?,
        };
        let mlp = MlpProfile {
            gate_frac: small(r)?,
            h_frac: small(r)?,
            x2_frac: small(r)?,
            out_frac: small(r)?,
            x3_frac: small(r)?,
        };
        let mut ns = Vec::with_capacity(3);
        for _ in 0..3 {
            ns.push(NormProfile {
                n_col: r.usize()?,
                in_frac: small(r)?,
                r_frac: small(r)?,
                eps_magnitude: r.u64()?,
                accuracy_bits: small(r)?,
            });
        }
        let probability = ProbabilityProfile {
            digit_bits: small(r)?,
            num_digits: small(r)?,
            frac_bits: small(r)?,
            out_frac_bits: small(r)?,
        };
        let label_rule = match r.u8()? {
            0 => LabelRule::RowAligned,
            1 => LabelRule::ShiftedNextToken,
            _ => return Err(WireError::BadTag),
        };
        let value = Self {
            trainable_gains,
            attention,
            mlp,
            norms: ns.try_into().map_err(|_| WireError::BadLength)?,
            probability,
            label_rule,
        };
        value.validate()?;
        Ok(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepStatement {
    pub profile: StepProfile,
    pub context: Vec<u8>,
    /// Tokens; eleven weights; eleven field gradients; scalar loss, in order.
    /// The legacy non-trainable-gain tag instead has eighteen roots.
    pub roots: Vec<Root>,
}
impl StepStatement {
    pub fn validate(&self) -> Result<(), WireError> {
        self.profile.validate()?;
        let count = if self.profile.trainable_gains {
            FORWARD_ROOTS
        } else {
            18
        };
        if self.context.len() > STEP_MAX_CONTEXT || self.roots.len() != count {
            return Err(WireError::NonCanonical);
        }
        for root in &self.roots {
            root.minimum()?;
        }
        Ok(())
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.profile.put(&mut out);
        wire::put_bytes(&mut out, &self.context);
        for root in &self.roots {
            root.put(&mut out);
        }
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, STEP_MAX_STATEMENT_BYTES)?;
        let mut r = Reader::new(bytes);
        let profile = StepProfile::get(&mut r)?;
        let context = blob(&mut r, STEP_MAX_CONTEXT)?.to_vec();
        let roots = get_roots(
            &mut r,
            if profile.trainable_gains {
                FORWARD_ROOTS
            } else {
                18
            },
        )?;
        r.finish()?;
        let value = Self {
            profile,
            context,
            roots,
        };
        value.validate()?;
        Ok(value)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericStepStatement {
    pub base: StepStatement,
    pub anchors: Root,
    pub recipe_sha256: [u8; 32],
}
impl NumericStepStatement {
    pub fn validate(&self) -> Result<(), WireError> {
        self.base.validate()?;
        self.base.profile.full()?;
        self.anchors.minimum()?;
        if self.base.roots.iter().any(|r| r.root == self.anchors.root) {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"PNUMSS01".to_vec();
        wire::put_bytes(&mut out, &self.base.to_bytes());
        wire::put_arr32(&mut out, &self.recipe_sha256);
        self.anchors.put(&mut out);
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, NUMERIC_STEP_MAX_STATEMENT_BYTES)?;
        let mut r = framed(bytes, b"PNUMSS01")?;
        let base = StepStatement::from_bytes(blob(&mut r, STEP_MAX_STATEMENT_BYTES)?)?;
        let recipe_sha256 = r.arr32()?;
        let anchors = Root::get(&mut r)?;
        r.finish()?;
        let value = Self {
            base,
            anchors,
            recipe_sha256,
        };
        value.validate()?;
        Ok(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackwardStatement {
    pub profile: StepProfile,
    pub anchor: Root,
    pub raw_inputs: Root,
    pub table: Root,
    pub local_ports: Vec<Root>,
    pub gradients: Vec<Root>,
    pub context: Vec<u8>,
    pub recipe_sha256: [u8; 32],
}
impl BackwardStatement {
    pub fn validate(&self) -> Result<(), WireError> {
        self.profile.full()?;
        if self.context.is_empty()
            || self.context.len() > BACKWARD_MAX_CONTEXT
            || self.local_ports.is_empty()
            || self.local_ports.len() > MAX_BACKWARD_PARTS
            || self.gradients.len() != TENSOR_COUNT
        {
            return Err(WireError::NonCanonical);
        }
        distinct_minimum_roots(
            [&self.anchor, &self.raw_inputs, &self.table]
                .into_iter()
                .chain(&self.local_ports)
                .chain(&self.gradients),
        )
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"PFBWST01".to_vec();
        wire::put_bytes(&mut out, &profile_image(&self.profile));
        for root in [&self.anchor, &self.raw_inputs, &self.table] {
            root.put(&mut out);
        }
        wire::put_len(&mut out, self.local_ports.len());
        for root in &self.local_ports {
            root.put(&mut out);
        }
        wire::put_len(&mut out, self.gradients.len());
        for root in &self.gradients {
            root.put(&mut out);
        }
        wire::put_bytes(&mut out, &self.context);
        wire::put_arr32(&mut out, &self.recipe_sha256);
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, BACKWARD_MAX_STATEMENT_BYTES)?;
        let mut r = framed(bytes, b"PFBWST01")?;
        let image = blob(&mut r, STEP_MAX_STATEMENT_BYTES)?;
        let embedded = StepStatement::from_bytes(image)?;
        if image != profile_image(&embedded.profile) {
            return Err(WireError::NonCanonical);
        }
        let anchor = Root::get(&mut r)?;
        let raw_inputs = Root::get(&mut r)?;
        let table = Root::get(&mut r)?;
        let count = r.read_len()?;
        if count == 0 || count > MAX_BACKWARD_PARTS {
            return Err(WireError::BadLength);
        }
        let local_ports = get_roots(&mut r, count)?;
        if r.read_len()? != TENSOR_COUNT {
            return Err(WireError::BadLength);
        }
        let gradients = get_roots(&mut r, TENSOR_COUNT)?;
        let context = blob(&mut r, BACKWARD_MAX_CONTEXT)?.to_vec();
        let recipe_sha256 = r.arr32()?;
        r.finish()?;
        let value = Self {
            profile: embedded.profile,
            anchor,
            raw_inputs,
            table,
            local_ports,
            gradients,
            context,
            recipe_sha256,
        };
        value.validate()?;
        Ok(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizerPolicy {
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizerStatement {
    pub policy: OptimizerPolicy,
    pub state: Root,
    /// All 116 words of W0, G1, G2, in that order.
    pub inputs: Vec<Root>,
    /// M1,V1,M2,V2,W1,W2,proxyW0,proxyW1,proxyW2, each with 116 words.
    pub outputs: Vec<Root>,
    pub batches: Vec<Root>,
    pub input_table: Root,
    pub output_table: Root,
}
impl OptimizerStatement {
    pub fn validate(&self) -> Result<(), WireError> {
        if self.inputs.len() != OPTIMIZER_INPUTS
            || self.outputs.len() != OPTIMIZER_OUTPUTS
            || self.batches.len() != OPTIMIZER_BATCHES
        {
            return Err(WireError::NonCanonical);
        }
        distinct_minimum_roots(
            std::iter::once(&self.state)
                .chain(&self.inputs)
                .chain(&self.outputs)
                .chain(&self.batches)
                .chain([&self.input_table, &self.output_table]),
        )
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"PFULLO01".to_vec();
        for digest in [
            &self.policy.run,
            &self.policy.profile,
            &self.policy.recipe_commitment,
        ] {
            wire::put_arr32(&mut out, digest);
        }
        self.policy.lr_policy.put(&mut out);
        for root in std::iter::once(&self.state)
            .chain(&self.inputs)
            .chain(&self.outputs)
            .chain(&self.batches)
            .chain([&self.input_table, &self.output_table])
        {
            root.put(&mut out);
        }
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, OPTIMIZER_MAX_STATEMENT_BYTES)?;
        let mut r = framed(bytes, b"PFULLO01")?;
        let policy = OptimizerPolicy {
            run: r.arr32()?,
            profile: r.arr32()?,
            recipe_commitment: r.arr32()?,
            lr_policy: LearningRatePolicy::get(&mut r)?,
        };
        let state = Root::get(&mut r)?;
        let inputs = get_roots(&mut r, OPTIMIZER_INPUTS)?;
        let outputs = get_roots(&mut r, OPTIMIZER_OUTPUTS)?;
        let batches = get_roots(&mut r, OPTIMIZER_BATCHES)?;
        let input_table = Root::get(&mut r)?;
        let output_table = Root::get(&mut r)?;
        r.finish()?;
        let value = Self {
            policy,
            state,
            inputs,
            outputs,
            batches,
            input_table,
            output_table,
        };
        value.validate()?;
        Ok(value)
    }
}

/// Auditor approval for one run, supplied independently of the proof package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
    /// Commitment to all 116 initial raw FP32 parameter words.
    pub initial_raw: Root,
    pub context: Vec<u8>,
}
impl Scope {
    pub fn validate(&self) -> Result<(), WireError> {
        if self.context.len() > SCOPE_MAX_CONTEXT {
            return Err(WireError::NonCanonical);
        }
        self.initial_raw.minimum()
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"PFHSCO01".to_vec();
        for digest in [&self.run, &self.profile, &self.recipe_commitment] {
            wire::put_arr32(&mut out, digest);
        }
        self.lr_policy.put(&mut out);
        self.initial_raw.put(&mut out);
        wire::put_bytes(&mut out, &self.context);
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, MAX_SCOPE_BYTES)?;
        let mut r = framed(bytes, b"PFHSCO01")?;
        let value = Self {
            run: r.arr32()?,
            profile: r.arr32()?,
            recipe_commitment: r.arr32()?,
            lr_policy: LearningRatePolicy::get(&mut r)?,
            initial_raw: Root::get(&mut r)?,
            context: blob(&mut r, SCOPE_MAX_CONTEXT)?.to_vec(),
        };
        r.finish()?;
        value.validate()?;
        Ok(value)
    }
}

/// The full public chain. No field contains a prover handle, private witness,
/// execution state, circuit program or unchecked opaque component image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub scope: Scope,
    pub first_step: NumericStepStatement,
    pub second_step: NumericStepStatement,
    pub first_backward: BackwardStatement,
    pub second_backward: BackwardStatement,
    pub optimizer: OptimizerStatement,
}
impl Statement {
    pub fn validate(&self) -> Result<(), WireError> {
        self.scope.validate()?;
        self.first_step.validate()?;
        self.second_step.validate()?;
        self.first_backward.validate()?;
        self.second_backward.validate()?;
        self.optimizer.validate()?;
        if self.first_step.base.profile != self.second_step.base.profile {
            return Err(WireError::NonCanonical);
        }
        for (forward, backward) in [
            (&self.first_step, &self.first_backward),
            (&self.second_step, &self.second_backward),
        ] {
            if backward.profile != forward.base.profile
                || backward.recipe_sha256 != forward.recipe_sha256
                || backward.anchor != forward.anchors
            {
                return Err(WireError::NonCanonical);
            }
        }
        let p = &self.optimizer.policy;
        if p.run != self.scope.run
            || p.profile != self.scope.profile
            || p.recipe_commitment != self.scope.recipe_commitment
            || p.lr_policy != self.scope.lr_policy
            || self.optimizer.inputs[0] != self.scope.initial_raw
        {
            return Err(WireError::NonCanonical);
        }
        Ok(())
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"PFHSTS01".to_vec();
        wire::put_bytes(&mut out, &self.scope.to_bytes());
        wire::put_bytes(&mut out, &self.first_step.to_bytes());
        wire::put_bytes(&mut out, &self.second_step.to_bytes());
        wire::put_bytes(&mut out, &self.first_backward.to_bytes());
        wire::put_bytes(&mut out, &self.second_backward.to_bytes());
        wire::put_bytes(&mut out, &self.optimizer.to_bytes());
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        bounded(bytes, MAX_STATEMENT_BYTES)?;
        let mut r = framed(bytes, b"PFHSTS01")?;
        let value = Self {
            scope: Scope::from_bytes(blob(&mut r, MAX_SCOPE_BYTES)?)?,
            first_step: NumericStepStatement::from_bytes(blob(
                &mut r,
                NUMERIC_STEP_MAX_STATEMENT_BYTES,
            )?)?,
            second_step: NumericStepStatement::from_bytes(blob(
                &mut r,
                NUMERIC_STEP_MAX_STATEMENT_BYTES,
            )?)?,
            first_backward: BackwardStatement::from_bytes(blob(
                &mut r,
                BACKWARD_MAX_STATEMENT_BYTES,
            )?)?,
            second_backward: BackwardStatement::from_bytes(blob(
                &mut r,
                BACKWARD_MAX_STATEMENT_BYTES,
            )?)?,
            optimizer: OptimizerStatement::from_bytes(blob(
                &mut r,
                OPTIMIZER_MAX_STATEMENT_BYTES,
            )?)?,
        };
        r.finish()?;
        value.validate()?;
        Ok(value)
    }
}

fn bounded(bytes: &[u8], max: usize) -> Result<(), WireError> {
    if bytes.len() > max {
        return Err(WireError::BadLength);
    }
    Ok(())
}
fn framed<'a>(bytes: &'a [u8], magic: &[u8; 8]) -> Result<Reader<'a>, WireError> {
    let mut r = Reader::new(bytes);
    if r.take(8)? != magic {
        return Err(WireError::BadFraming);
    }
    Ok(r)
}
fn small(r: &mut Reader<'_>) -> Result<u32, WireError> {
    u32::try_from(r.usize()?).map_err(|_| WireError::BadLength)
}
fn blob<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
fn get_roots(r: &mut Reader<'_>, count: usize) -> Result<Vec<Root>, WireError> {
    if count > r.remaining() / ROOT_BYTES {
        return Err(WireError::BadLength);
    }
    (0..count).map(|_| Root::get(r)).collect()
}
fn distinct_minimum_roots<'a>(roots: impl IntoIterator<Item = &'a Root>) -> Result<(), WireError> {
    let mut seen = HashSet::new();
    for root in roots {
        root.minimum()?;
        if !seen.insert(root.root) {
            return Err(WireError::NonCanonical);
        }
    }
    Ok(())
}
fn profile_image(profile: &StepProfile) -> Vec<u8> {
    StepStatement {
        profile: profile.clone(),
        context: Vec::new(),
        roots: vec![
            Root {
                variables: MIN_VARIABLES,
                hide: true,
                root: [0; 32]
            };
            FORWARD_ROOTS
        ],
    }
    .to_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn root(tag: u8) -> Root {
        Root {
            variables: MIN_VARIABLES,
            hide: true,
            root: [tag; 32],
        }
    }
    fn profile() -> StepProfile {
        StepProfile {
            trainable_gains: true,
            attention: AttentionProfile {
                n1_frac: 10,
                rope_out_frac: 21,
                v_pre_frac: 12,
                requant_frac: 13,
                attn_frac: 20,
                head_domain: true,
            },
            mlp: MlpProfile {
                gate_frac: 20,
                h_frac: 25,
                x2_frac: 10,
                out_frac: 4,
                x3_frac: 12,
            },
            norms: std::array::from_fn(|i| NormProfile {
                n_col: 2,
                in_frac: [4, 10, 10][i],
                r_frac: [6, 6, 7][i],
                eps_magnitude: 1,
                accuracy_bits: 8,
            }),
            probability: ProbabilityProfile {
                digit_bits: 8,
                num_digits: 4,
                frac_bits: 21,
                out_frac_bits: 30,
            },
            label_rule: LabelRule::ShiftedNextToken,
        }
    }
    fn forward(tag: u8) -> NumericStepStatement {
        NumericStepStatement {
            base: StepStatement {
                profile: profile(),
                context: vec![tag; 32],
                roots: (1..=24).map(root).collect(),
            },
            anchors: root(tag),
            recipe_sha256: [7; 32],
        }
    }
    fn backward(anchor: Root, start: u8) -> BackwardStatement {
        BackwardStatement {
            profile: profile(),
            anchor,
            raw_inputs: root(start),
            table: root(start + 1),
            local_ports: vec![root(start + 2), root(start + 3)],
            gradients: (start + 4..start + 15).map(root).collect(),
            context: vec![3; 32],
            recipe_sha256: [7; 32],
        }
    }
    fn statement() -> Statement {
        let scope = Scope {
            run: [1; 32],
            profile: [2; 32],
            recipe_commitment: [3; 32],
            lr_policy: LearningRatePolicy::new([[1, 0x3f80_0000]; 2]).unwrap(),
            initial_raw: root(200),
            context: b"independent approval".to_vec(),
        };
        Statement {
            first_step: forward(50),
            second_step: forward(51),
            first_backward: backward(root(50), 60),
            second_backward: backward(root(51), 80),
            optimizer: OptimizerStatement {
                policy: OptimizerPolicy {
                    run: scope.run,
                    profile: scope.profile,
                    recipe_commitment: scope.recipe_commitment,
                    lr_policy: scope.lr_policy,
                },
                state: root(100),
                inputs: vec![scope.initial_raw.clone(), root(101), root(102)],
                outputs: (103..112).map(root).collect(),
                batches: (112..128).map(root).collect(),
                input_table: root(128),
                output_table: root(129),
            },
            scope,
        }
    }
    #[test]
    fn complete_public_statement_round_trips_without_arithmetic_dependencies() {
        let s = statement();
        s.validate().unwrap();
        let bytes = s.to_bytes();
        assert_eq!(&bytes[..8], b"PFHSTS01");
        let decoded = Statement::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, s);
        assert_eq!(decoded.to_bytes(), bytes);
        assert_eq!(Scope::from_bytes(&s.scope.to_bytes()).unwrap(), s.scope);
        assert_eq!(
            NumericStepStatement::from_bytes(&s.first_step.to_bytes()).unwrap(),
            s.first_step
        );
        assert_eq!(
            BackwardStatement::from_bytes(&s.first_backward.to_bytes()).unwrap(),
            s.first_backward
        );
        assert_eq!(
            OptimizerStatement::from_bytes(&s.optimizer.to_bytes()).unwrap(),
            s.optimizer
        );
        assert_eq!(
            Root {
                variables: MIN_VARIABLES,
                hide: true,
                root: [0; 32]
            }
            .validate(),
            Ok(())
        );
    }
    #[test]
    fn every_truncation_and_trailing_payload_is_rejected() {
        let bytes = statement().to_bytes();
        for end in 0..bytes.len() {
            assert!(
                Statement::from_bytes(&bytes[..end]).is_err(),
                "prefix {end}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert_eq!(
            Statement::from_bytes(&trailing),
            Err(WireError::TrailingBytes)
        );
        assert_eq!(
            Statement::from_bytes(&vec![0; MAX_STATEMENT_BYTES + 1]),
            Err(WireError::BadLength)
        );
    }
    #[test]
    fn unknown_versions_bad_tags_and_huge_lengths_are_rejected() {
        let mut bytes = statement().to_bytes();
        bytes[7] = b'2';
        assert_eq!(Statement::from_bytes(&bytes), Err(WireError::BadFraming));
        let mut bytes = statement().to_bytes();
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(Statement::from_bytes(&bytes), Err(WireError::BadLength));
        let mut bytes = statement().first_step.base.to_bytes();
        bytes[48] = 2; // attention head-domain bool after five fixed u64 knobs.
        assert_eq!(
            StepStatement::from_bytes(&bytes),
            Err(WireError::NonCanonical)
        );
        let mut bytes = statement().first_step.base.to_bytes();
        bytes[241] = 2; // label rule follows profile's fixed-size fields.
        assert_eq!(StepStatement::from_bytes(&bytes), Err(WireError::BadTag));
    }
    #[test]
    fn roots_counts_and_shared_boundaries_are_screened() {
        let mut s = statement();
        s.scope.initial_raw.hide = false;
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.optimizer.outputs[0].variables = MAX_VARIABLES;
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.first_backward.local_ports.clear();
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.first_backward.local_ports = (0..MAX_BACKWARD_PARTS + 1).map(|_| root(90)).collect();
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.first_backward.gradients.pop();
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.optimizer.batches.pop();
        assert!(Statement::from_bytes(&s.to_bytes()).is_err());
        let mut s = statement();
        s.first_backward.local_ports[0] = s.first_backward.table.clone();
        assert!(s.validate().is_err());
        let mut s = statement();
        s.first_step.anchors = s.first_step.base.roots[0].clone();
        assert!(s.validate().is_err());
        let mut s = statement();
        s.first_backward.recipe_sha256[0] ^= 1;
        assert!(s.validate().is_err());
        let mut s = statement();
        s.optimizer.policy.run[0] ^= 1;
        assert!(s.validate().is_err());
    }
    #[test]
    fn learning_rate_positive_finite_intervals_are_canonical() {
        for pair in [
            [0, 1],
            [2, 1],
            [1, 0x3f80_0001],
            [1, 0x8000_0000],
            [0x7f80_0000, 0x7f80_0000],
            [0x7fc0_0000, 0x7fc0_0000],
        ] {
            assert!(LearningRatePolicy::new([pair, [1, 1]]).is_err());
        }
        let p = LearningRatePolicy::new([[1, 1], [0x3f80_0000, 0x3f80_0000]]).unwrap();
        assert_eq!(
            p.canonical_bytes().len(),
            LEARNING_RATE_POLICY_DOMAIN.len() + 16
        );
        let mut bytes = statement().scope.to_bytes();
        bytes[104..108].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(Scope::from_bytes(&bytes), Err(WireError::NonCanonical));
    }
    #[test]
    fn profile_bounds_refuse_before_overflow_and_allow_existing_endpoints() {
        let p = profile();
        p.validate().unwrap();
        let mutations: &[fn(&mut StepProfile)] = &[
            |p| p.attention.n1_frac = u32::MAX,
            |p| p.attention.attn_frac = 12,
            |p| p.attention.head_domain = false,
            |p| p.mlp.gate_frac = 61,
            |p| {
                p.mlp.h_frac = 60;
                p.mlp.out_frac = 3;
            },
            |p| p.norms[0].n_col = usize::MAX,
            |p| p.norms[0].in_frac = u32::MAX,
            |p| p.norms[0].r_frac = u32::MAX,
            |p| p.norms[0].eps_magnitude = 0,
            |p| p.norms[0].accuracy_bits = 7,
            |p| p.probability.digit_bits = 7,
            |p| p.probability.num_digits = 8,
            |p| p.probability.frac_bits = 61,
            |p| p.probability.out_frac_bits = 29,
        ];
        for mutate in mutations {
            let mut p = p.clone();
            mutate(&mut p);
            assert!(p.validate().is_err());
        }
        let mut endpoints = p;
        endpoints.norms[0] = NormProfile {
            n_col: 2,
            in_frac: 23,
            r_frac: 39,
            eps_magnitude: 1,
            accuracy_bits: u32::MAX,
        };
        endpoints.mlp.h_frac = 60;
        endpoints.mlp.out_frac = 2;
        endpoints.probability.num_digits = 7;
        endpoints.validate().unwrap();
        let mut legacy = statement().first_step.base;
        legacy.profile.trainable_gains = false;
        legacy.roots.truncate(18);
        assert_eq!(
            StepStatement::from_bytes(&legacy.to_bytes()).unwrap(),
            legacy
        );
        assert!(
            NumericStepStatement {
                base: legacy,
                anchors: root(99),
                recipe_sha256: [0; 32]
            }
            .validate()
            .is_err()
        );
    }
    #[test]
    fn security_parameters_are_fixed_by_the_wire_version() {
        assert_eq!((PCS_QUERIES, MIN_VARIABLES, MAX_VARIABLES), (896, 15, 23));
        assert_eq!(
            (MAX_NATIVE_OPENINGS, NATIVE_MIN_SOUNDNESS_BITS, MAX_ROOTS),
            (5, 100, 32)
        );
        assert_eq!(
            (MAX_BACKWARD_PARTS, OPTIMIZER_BATCHES, PARAMETER_COUNT),
            (93, 16, 116)
        );
        assert_eq!(TENSOR_LENGTHS.iter().sum::<usize>(), PARAMETER_COUNT);
    }
}
