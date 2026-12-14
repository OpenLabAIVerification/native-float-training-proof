//! Canonical statement and stage contracts for ONE frozen compiled CPU linear
//! layer (M=8,K=32,N=16), not a transformer or next-token training proof.
//!
//! Structural validation is not proof verification. Initial-state checks, complete
//! 512-master conversion, input quantization, forward GEMM, loss and backward
//! and FP8 metadata have scalar verifiers. Clipping/AdamW has a separate multi-packet verifier.
//! Descriptor hashes identify this
//! specification; they are NOT arithmetic Program digests or security proofs.
//! The statement-only entry point fails closed: complete acceptance still
//! requires the full proof bundle and its composition inventory.
//!
//! Architecture, dimensions, numerical rules, fixed synthetic incoming seed,
//! optimizer constants and Merkle roots are public. Tensor contents remain
//! private under the existing conditional native PCS/masking assumptions.
//! Auditors must authenticate their expected statement independently; parsing
//! a prover's well-formed statement is not authorization for its roots.
use super::fp8_conversion as conversion;
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};

pub const CPU_PROFILE: [u8; 32] = conversion::CPU_PROFILE;
pub const M: usize = 8;
pub const K: usize = 32;
pub const N: usize = 16;
pub const HISTORY: usize = 1024;
pub const ROLE_COUNT: usize = 26;
pub const STAGE_COUNT: usize = 8;
const MAGIC: &[u8; 8] = b"CPULYR01";
pub const MAX_STATEMENT_BYTES: usize =
    8 + 32 + 32 + 32 + 3 * 8 + 8 + ROLE_COUNT * (1 + 1 + 8 + 8 + 1 + 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Encoding {
    Fp32Bits = 1,
    Bf16Bits = 2,
    /// FP32 word whose low sixteen bits are zero: the exact BF16 expansion.
    Bf16ExpandedFp32Bits = 3,
    E4m3fnCode = 4,
    SignedI32Bits = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Role {
    MasterFp32,
    InputBf16,
    WeightBf16Expanded,
    WeightE4m3fn,
    InputE4m3fn,
    InitialAdamM,
    InitialAdamV,
    InitialAdamCount,
    InitialScalesFp32,
    InitialHistoriesFp32,
    ComputeScalesBf16,
    ComputeHistoriesBf16,
    OutputBf16,
    LossFp32,
    InputGradientBf16,
    LocalWeightGradientBf16,
    WeightGradientFp32,
    GradientNormFp32,
    ClippedGradientFp32,
    NextAdamM,
    NextAdamV,
    NextAdamCount,
    ReturnedUpdateFp32,
    NextMasterFp32,
    OverwriteScalesFp32,
    OverwriteHistoriesFp32,
}
pub const ROLES: [Role; ROLE_COUNT] = [
    Role::MasterFp32,
    Role::InputBf16,
    Role::WeightBf16Expanded,
    Role::WeightE4m3fn,
    Role::InputE4m3fn,
    Role::InitialAdamM,
    Role::InitialAdamV,
    Role::InitialAdamCount,
    Role::InitialScalesFp32,
    Role::InitialHistoriesFp32,
    Role::ComputeScalesBf16,
    Role::ComputeHistoriesBf16,
    Role::OutputBf16,
    Role::LossFp32,
    Role::InputGradientBf16,
    Role::LocalWeightGradientBf16,
    Role::WeightGradientFp32,
    Role::GradientNormFp32,
    Role::ClippedGradientFp32,
    Role::NextAdamM,
    Role::NextAdamV,
    Role::NextAdamCount,
    Role::ReturnedUpdateFp32,
    Role::NextMasterFp32,
    Role::OverwriteScalesFp32,
    Role::OverwriteHistoriesFp32,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleSpec {
    pub role: Role,
    pub name: &'static str,
    pub encoding: Encoding,
    pub words: usize,
    pub shape: &'static [usize],
}
pub fn role_spec(role: Role) -> RoleSpec {
    use Encoding::*;
    use Role::*;
    let (name, encoding, words, shape): (_, _, _, &'static [usize]) = match role {
        MasterFp32 => ("master-fp32", Fp32Bits, N * K, &[N, K]),
        InputBf16 => ("input-bf16", Bf16Bits, M * K, &[M, K]),
        WeightBf16Expanded => (
            "weight-bf16-expanded-fp32",
            Bf16ExpandedFp32Bits,
            N * K,
            &[N, K],
        ),
        WeightE4m3fn => ("weight-e4m3fn", E4m3fnCode, N * K, &[N, K]),
        InputE4m3fn => ("input-e4m3fn", E4m3fnCode, M * K, &[M, K]),
        InitialAdamM => ("initial-adam-m", Fp32Bits, N * K, &[N, K]),
        InitialAdamV => ("initial-adam-v", Fp32Bits, N * K, &[N, K]),
        InitialAdamCount => ("initial-adam-count", SignedI32Bits, 1, &[]),
        InitialScalesFp32 => ("initial-scales-fp32", Fp32Bits, 3, &[3]),
        InitialHistoriesFp32 => (
            "initial-histories-fp32",
            Fp32Bits,
            3 * HISTORY,
            &[3, HISTORY],
        ),
        ComputeScalesBf16 => ("compute-scales-bf16", Bf16Bits, 3, &[3]),
        ComputeHistoriesBf16 => (
            "compute-histories-bf16",
            Bf16Bits,
            3 * HISTORY,
            &[3, HISTORY],
        ),
        OutputBf16 => ("output-bf16", Bf16Bits, M * N, &[M, N]),
        LossFp32 => ("synthetic-loss-fp32", Fp32Bits, 1, &[]),
        InputGradientBf16 => ("input-gradient-bf16", Bf16Bits, M * K, &[M, K]),
        LocalWeightGradientBf16 => ("local-weight-gradient-bf16", Bf16Bits, N * K, &[N, K]),
        WeightGradientFp32 => ("stored-weight-gradient-fp32", Fp32Bits, N * K, &[N, K]),
        GradientNormFp32 => ("gradient-norm-fp32", Fp32Bits, 1, &[]),
        ClippedGradientFp32 => ("clipped-gradient-fp32", Fp32Bits, N * K, &[N, K]),
        NextAdamM => ("next-adam-m", Fp32Bits, N * K, &[N, K]),
        NextAdamV => ("next-adam-v", Fp32Bits, N * K, &[N, K]),
        NextAdamCount => ("next-adam-count", SignedI32Bits, 1, &[]),
        ReturnedUpdateFp32 => ("returned-update-fp32", Fp32Bits, N * K, &[N, K]),
        NextMasterFp32 => ("next-master-fp32", Fp32Bits, N * K, &[N, K]),
        OverwriteScalesFp32 => ("overwrite-and-persisted-scales-fp32", Fp32Bits, 3, &[3]),
        OverwriteHistoriesFp32 => (
            "overwrite-and-persisted-histories-fp32",
            Fp32Bits,
            3 * HISTORY,
            &[3, HISTORY],
        ),
    };
    RoleSpec {
        role,
        name,
        encoding,
        words,
        shape,
    }
}

/// Each entry is a distinct physical allocation. Logical aliases use the same
/// Role/View below; they must not acquire a second root or opening allowance.
#[derive(Clone)]
pub struct Boundary {
    pub role: Role,
    pub encoding: Encoding,
    pub words: usize,
    pub root: Root,
}
#[derive(Clone)]
pub struct Statement {
    pub profile: [u8; 32],
    pub run: [u8; 32],
    pub relation_plan: [u8; 32],
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub boundaries: Vec<Boundary>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Shape,
    Plan,
    Boundary,
    Root,
    Conversion,
    UnimplementedStage(Stage),
    ProofBundleRequired,
}

impl Statement {
    pub fn new(run: [u8; 32], roots: [Root; ROLE_COUNT]) -> Result<Self, Error> {
        let boundaries = ROLES
            .into_iter()
            .zip(roots)
            .map(|(role, root)| {
                let spec = role_spec(role);
                Boundary {
                    role,
                    encoding: spec.encoding,
                    words: spec.words,
                    root,
                }
            })
            .collect();
        let value = Self {
            profile: CPU_PROFILE,
            run,
            relation_plan: relation_plan_digest(),
            m: M,
            k: K,
            n: N,
            boundaries,
        };
        validate_statement(&value)?;
        Ok(value)
    }
}
pub fn validate_statement(st: &Statement) -> Result<(), Error> {
    if st.profile != CPU_PROFILE {
        return Err(Error::Profile);
    }
    if (st.m, st.k, st.n) != (M, K, N) {
        return Err(Error::Shape);
    }
    if st.relation_plan != relation_plan_digest() {
        return Err(Error::Plan);
    }
    if st.boundaries.len() != ROLE_COUNT {
        return Err(Error::Boundary);
    }
    let mut seen = HashSet::new();
    for (expected, boundary) in ROLES.iter().zip(&st.boundaries) {
        let spec = role_spec(*expected);
        if boundary.role != *expected
            || boundary.encoding != spec.encoding
            || boundary.words != spec.words
        {
            return Err(Error::Boundary);
        }
        if boundary.root.variables != pcs::MIN_VARIABLES
            || pcs::geometry(&boundary.root).is_err()
            || !seen.insert(boundary.root.commitment.root)
        {
            return Err(Error::Root);
        }
    }
    Ok(())
}
pub fn root(st: &Statement, role: Role) -> Result<&Root, Error> {
    validate_statement(st)?;
    Ok(&st.boundaries[role as usize].root)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage {
    FreshDomainAndComputeState,
    MasterConversion,
    InputAndSeedQuantization,
    ForwardDot,
    SyntheticLoss,
    CustomBackward,
    ClippingAndAdamW,
    QuantizationStateOverwrite,
}
pub const STAGES: [Stage; STAGE_COUNT] = [
    Stage::FreshDomainAndComputeState,
    Stage::MasterConversion,
    Stage::InputAndSeedQuantization,
    Stage::ForwardDot,
    Stage::SyntheticLoss,
    Stage::CustomBackward,
    Stage::ClippingAndAdamW,
    Stage::QuantizationStateOverwrite,
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub role: Role,
    pub offset: usize,
    pub words: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub name: &'static str,
    pub view: View,
}
fn port(name: &'static str, role: Role) -> Port {
    Port {
        name,
        view: View {
            role,
            offset: 0,
            words: role_spec(role).words,
        },
    }
}
fn slice(name: &'static str, role: Role, offset: usize, words: usize) -> Port {
    Port {
        name,
        view: View {
            role,
            offset,
            words,
        },
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithmeticVerifier {
    Unimplemented,
    FreshDomainAndComputeState,
    FullMasterConversion,
    InputQuantization,
    ForwardDot,
    SyntheticLoss,
    CustomBackward,
    ClippingAndAdamWBundle,
    QuantizationStateOverwrite,
}
pub struct StageContract {
    pub stage: Stage,
    pub relation_descriptor_id: &'static str,
    pub obligations: &'static str,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    pub arithmetic_verifier: ArithmeticVerifier,
}

const FRESH: &str = "Constrain finite BF16 input |x|<=4 and finite FP32 masters |w|<=0.5, including admitted signed zero/subnormals; constrain every initial m/v word to positive FP32 zero, signed-i32 count to zero, all three initial scales to FP32 +1, all 3072 histories to FP32 +0. Constrain whole-tree JMP FP32->BF16 RNE metadata casts. These are witness equations, not assumptions supplied by role names or a profile hash.";
const MASTER: &str = "For all 512 coordinates in row-major [N,K] order, preserve raw FP32 masters, constrain |w|<=0.5, BF16 RNE cast expanded to an FP32 word with low16 zero, then standard E4M3FN saturated RNE at unit scale, including ties and signed zero. Never substitute direct FP32->FP8 for the BF16-staged conversion or impose an F40 grid.";
const INPUT: &str = "Read the same bounded BF16 input and compute-scale views. Constrain all compute scales to BF16 +1 as already linked from fresh state; quantize every input word to standard E4M3FN RNE at unit scale. The incoming gradient is the PUBLIC fixed BF16 seed, and its standard E5M2 RNE unit-scale codes are verifier-owned constants, not prover-supplied values.";
const FORWARD: &str = "Y[b,n]=BF16_RNE(dot_k(expand_E4M3FN(X[b,k]),expand_E4M3FN(W[n,k]))), all b<8,n<16,k<32, with FP32 multiplication/accumulation, +0 initialization and the captured CPU exact-sum/+0 rule on the bounded domain. Each declared output conversion is proved. Operand transposes/layouts are fixed by these indices; binary-to-model correspondence remains an explicit native primitive assumption, not established by metadata.";
const LOSS: &str = "Synthetic linear loss only: sum FP32(Y)*FP32(public BF16 dy), not cross entropy or next-token loss. Use four FP32 RNE FMA lanes initially +0; for b=0,4 and c=0..15, lane l reads Y[b+l,c]*dy[b+l,c]. Finish with separately rounded (lane0+lane1)+(lane2+lane3). Prove BF16 expansion and all declared arithmetic results.";
const BACKWARD: &str = "Prove the pinned Haliax custom VJP, not the mathematical derivative of discrete rounding: dX[b,k]=BF16_RNE(sum_n expand_E5M2(dy[b,n])*expand_E4M3FN(W[n,k])); local_dW[n,k]=BF16_RNE(sum_b expand_E5M2(dy[b,n])*expand_E4M3FN(X[b,k])). Dot initialization, FP32 exact-sum/+0 behavior and output RNE match the forward primitive rules. Stored dW is the exact FP32 expansion of that same local BF16 gradient through the declared JMP cast adjoint. The same quantized input/weight roots and fixed seed must be used.";
const OPTIMIZER: &str = "Read all 512 stored FP32 gradients and the original raw masters, with linked initial m/v=+0 and count=0; prove next count=1. All FP32 arithmetic has RNE and the recovered input/output flush-to-signed-zero rule. Norm: four FP32 FMA lanes initially +0, for rows b=0,4,8,12 and columns c=0..31, lane l squares g[b+l,c]; horizontal (0+1)+(2+3), then rounded sqrt. q=g when norm<1, otherwise separately rounded g/norm. m=FMA(f32(.1),q,+0); v=FMA(f32(.05),Mul(q,q),+0). At count1 the stored f32 beta powers equal the stored betas; reciprocal bias denominators are Div(1,Add(1,-f32(.9))) and Div(1,Add(1,-f32(.95))); mh/vh use rounded multiplication by those reciprocals. ratio=Div(mh,Add(Sqrt(vh),f32(1e-8))). direction=FMA(f32(.1),original_master,ratio). Returned update=Mul(f32(-.0006),direction), while next master=FMA(f32(-.0006),direction,original_master), not Add(master,rounded update). Prove signs, comparisons, legality, zero cases and all rounding/FTZ boundaries; no alternate optimizer or schedule is selected by the prover.";
const METADATA: &str = "Read the same original BF16 input, staged BF16 weights and linked compute scales/histories. Initial histories are +0, so all three new scales remain FP32 +1. Histories shift under the pinned stock update: slot0 is FP32 expansion of finite BF16 absolute maximum, with BF16-subnormal amax flushed to +0; tails1023 are +0. Input/weight amax depend on those private source roots; seed amax is the fixed public BF16 0.234375. The FP32 overwrites bypass AdamW and are exactly the persisted next model state; these aliases use the SAME committed allocation/view, not new roots.";

pub fn stage_contract(stage: Stage) -> StageContract {
    use Role::*;
    use Stage::*;
    let (id, obligations, inputs, outputs, arithmetic_verifier) = match stage {
        FreshDomainAndComputeState => (
            "compiled-cpu-linear-fresh-domain-and-jmp-state-v1",
            FRESH,
            vec![
                port("master", MasterFp32),
                port("input", InputBf16),
                port("m0", InitialAdamM),
                port("v0", InitialAdamV),
                port("count0", InitialAdamCount),
                port("scales0", InitialScalesFp32),
                port("histories0", InitialHistoriesFp32),
            ],
            vec![
                port("compute-scales", ComputeScalesBf16),
                port("compute-histories", ComputeHistoriesBf16),
            ],
            ArithmeticVerifier::FreshDomainAndComputeState,
        ),
        MasterConversion => (
            "compiled-cpu-linear-all512-staged-master-conversion-v1",
            MASTER,
            vec![port("master", MasterFp32)],
            vec![
                port("weight-bf16-expanded", WeightBf16Expanded),
                port("weight-e4m3fn", WeightE4m3fn),
            ],
            ArithmeticVerifier::FullMasterConversion,
        ),
        InputAndSeedQuantization => (
            "compiled-cpu-linear-input-and-public-seed-quantization-v1",
            INPUT,
            vec![
                port("input", InputBf16),
                port("compute-scales", ComputeScalesBf16),
            ],
            vec![port("input-e4m3fn", InputE4m3fn)],
            ArithmeticVerifier::InputQuantization,
        ),
        ForwardDot => (
            "compiled-cpu-linear-forward-dot-and-bf16-output-v1",
            FORWARD,
            vec![
                port("input-e4m3fn", InputE4m3fn),
                port("weight-e4m3fn", WeightE4m3fn),
                port("compute-scales", ComputeScalesBf16),
            ],
            vec![port("output", OutputBf16)],
            ArithmeticVerifier::ForwardDot,
        ),
        SyntheticLoss => (
            "compiled-cpu-linear-fixed-seed-fma-loss-v1",
            LOSS,
            vec![port("output", OutputBf16)],
            vec![port("loss", LossFp32)],
            ArithmeticVerifier::SyntheticLoss,
        ),
        CustomBackward => (
            "compiled-cpu-linear-haliax-custom-vjp-v1",
            BACKWARD,
            vec![
                port("input-e4m3fn", InputE4m3fn),
                port("weight-e4m3fn", WeightE4m3fn),
                port("compute-scales", ComputeScalesBf16),
            ],
            vec![
                port("input-gradient", InputGradientBf16),
                port("local-weight-gradient", LocalWeightGradientBf16),
                port("stored-weight-gradient", WeightGradientFp32),
            ],
            ArithmeticVerifier::CustomBackward,
        ),
        ClippingAndAdamW => (
            "compiled-cpu-linear-fresh-clip-and-adamw-fma-ftz-v1",
            OPTIMIZER,
            vec![
                port("master", MasterFp32),
                port("gradient", WeightGradientFp32),
                port("m0", InitialAdamM),
                port("v0", InitialAdamV),
                port("count0", InitialAdamCount),
            ],
            vec![
                port("gradient-norm", GradientNormFp32),
                port("clipped-gradient", ClippedGradientFp32),
                port("m1", NextAdamM),
                port("v1", NextAdamV),
                port("count1", NextAdamCount),
                port("returned-update", ReturnedUpdateFp32),
                port("next-master", NextMasterFp32),
            ],
            ArithmeticVerifier::ClippingAndAdamWBundle,
        ),
        QuantizationStateOverwrite => (
            "compiled-cpu-linear-amax-and-overwrite-persistence-v1",
            METADATA,
            vec![
                port("input", InputBf16),
                port("weight-bf16-expanded", WeightBf16Expanded),
                port("compute-scales", ComputeScalesBf16),
                port("compute-histories", ComputeHistoriesBf16),
            ],
            vec![
                port("overwrite-scales", OverwriteScalesFp32),
                port("overwrite-histories", OverwriteHistoriesFp32),
            ],
            ArithmeticVerifier::QuantizationStateOverwrite,
        ),
    };
    StageContract {
        stage,
        relation_descriptor_id: id,
        obligations,
        inputs,
        outputs,
        arithmetic_verifier,
    }
}
pub fn stage_contracts() -> Vec<StageContract> {
    STAGES.into_iter().map(stage_contract).collect()
}

/// Scale/history packing is fixed: input, kernel, output-gradient. Persisted
/// metadata and overwrite returns intentionally reference the same root/slice.
pub fn return_bindings() -> Vec<Port> {
    use Role::*;
    let mut ports = vec![
        port("loss", LossFp32),
        port("output", OutputBf16),
        port("input-gradient", InputGradientBf16),
        port("trainable-weight-gradient", WeightGradientFp32),
        port("next-model-master", NextMasterFp32),
        port("next-optimizer-m", NextAdamM),
        port("next-optimizer-v", NextAdamV),
        port("next-optimizer-count", NextAdamCount),
        port("returned-weight-update", ReturnedUpdateFp32),
    ];
    for (index, (scale, history, persisted_scale, persisted_history)) in [
        (
            "overwrite-input-scale",
            "overwrite-input-history",
            "persisted-input-scale",
            "persisted-input-history",
        ),
        (
            "overwrite-kernel-scale",
            "overwrite-kernel-history",
            "persisted-kernel-scale",
            "persisted-kernel-history",
        ),
        (
            "overwrite-output-gradient-scale",
            "overwrite-output-gradient-history",
            "persisted-output-gradient-scale",
            "persisted-output-gradient-history",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        ports.push(slice(scale, OverwriteScalesFp32, index, 1));
        ports.push(slice(persisted_scale, OverwriteScalesFp32, index, 1));
        ports.push(slice(
            history,
            OverwriteHistoriesFp32,
            index * HISTORY,
            HISTORY,
        ));
        ports.push(slice(
            persisted_history,
            OverwriteHistoriesFp32,
            index * HISTORY,
            HISTORY,
        ));
    }
    ports
}

/// Exact PUBLIC BF16 seed, generated with integer operations. Its values are
/// dy[r,c]=BF16((((16*r+c)*11) mod31 -15)/64), not private training labels.
pub fn fixed_seed_bf16() -> [u16; M * N] {
    std::array::from_fn(|index| {
        let numerator = ((index * 11) % 31) as i32 - 15;
        if numerator == 0 {
            return 0;
        }
        let magnitude = numerator.unsigned_abs();
        let leading = 31 - magnitude.leading_zeros();
        let exponent = leading + 121; // leading - 6 + BF16 bias127.
        let significand = magnitude << (7 - leading);
        (u16::from(numerator < 0) << 15) | ((exponent as u16) << 7) | ((significand as u16) - 128)
    })
}
/// Exact public unit-scale E5M2 RNE codes of the seed above. Magnitudes have
/// at most four binary digits, so this integer rounding covers every seed.
pub fn fixed_seed_e5m2() -> [u8; M * N] {
    std::array::from_fn(|index| {
        let numerator = ((index * 11) % 31) as i32 - 15;
        if numerator == 0 {
            return 0;
        }
        let magnitude = numerator.unsigned_abs();
        let leading = 31 - magnitude.leading_zeros();
        let mut exponent = leading as i32 - 6 + 15;
        let mut significand = if leading <= 2 {
            magnitude << (2 - leading)
        } else {
            let lower = magnitude >> 1;
            lower + u32::from((magnitude & 1) != 0 && (lower & 1) != 0)
        };
        if significand == 8 {
            significand = 4;
            exponent += 1;
        }
        (u8::from(numerator < 0) << 7) | ((exponent as u8) << 2) | (significand as u8 - 4)
    })
}
/// Literal binary32 optimizer constants, in this canonical order: beta1,
/// beta2, epsilon, negative LR, one, .1 moment coefficient, .05 coefficient,
/// weight decay. Constants are public in this frozen component profile.
pub const OPTIMIZER_CONSTANTS: [u32; 8] = [
    0x3f666666, 0x3f733333, 0x322bcc77, 0xba1d4952, 0x3f800000, 0x3dcccccd, 0x3d4ccccd, 0x3dcccccd,
];
fn absorb_text(hash: &mut Sha256, text: &str) {
    hash.update((text.len() as u64).to_le_bytes());
    hash.update(text.as_bytes());
}
fn absorb_port(hash: &mut Sha256, port: &Port) {
    absorb_text(hash, port.name);
    hash.update([port.view.role as u8]);
    hash.update((port.view.offset as u64).to_le_bytes());
    hash.update((port.view.words as u64).to_le_bytes());
}
pub fn relation_descriptor_digest(stage: Stage) -> [u8; 32] {
    let contract = stage_contract(stage);
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-LINEAR-RELATION-DESCRIPTOR-v1\0");
    hash.update([stage as u8]);
    absorb_text(&mut hash, contract.relation_descriptor_id);
    absorb_text(&mut hash, contract.obligations);
    for ports in [&contract.inputs, &contract.outputs] {
        hash.update((ports.len() as u64).to_le_bytes());
        for port in ports {
            absorb_port(&mut hash, port);
        }
    }
    hash.finalize().into()
}
pub fn relation_plan_digest() -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-LINEAR-APPROVED-PLAN-v1\0");
    hash.update(CPU_PROFILE);
    for role in ROLES {
        let spec = role_spec(role);
        hash.update([role as u8, spec.encoding as u8]);
        absorb_text(&mut hash, spec.name);
        hash.update((spec.words as u64).to_le_bytes());
        hash.update((spec.shape.len() as u64).to_le_bytes());
        for axis in spec.shape {
            hash.update((*axis as u64).to_le_bytes());
        }
    }
    for stage in STAGES {
        hash.update(relation_descriptor_digest(stage));
    }
    for port in return_bindings() {
        absorb_port(&mut hash, &port);
    }
    for word in fixed_seed_bf16() {
        hash.update(word.to_le_bytes());
    }
    hash.update(fixed_seed_e5m2());
    for word in OPTIMIZER_CONSTANTS {
        hash.update(word.to_le_bytes());
    }
    hash.finalize().into()
}
pub fn statement_digest(st: &Statement) -> Result<[u8; 32], Error> {
    validate_statement(st)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-LINEAR-STATEMENT-v1\0");
    hash.update(statement_to_bytes(st));
    Ok(hash.finalize().into())
}
/// Whole-layer envelope context for an approved stage proof. This is NOT claimed
/// to be consumed by the existing standalone conversion proof, whose actual
/// context is exposed separately below and binds only its three roots/run.
pub fn stage_context(st: &Statement, stage: Stage) -> Result<[u8; 32], Error> {
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-LINEAR-STAGE-ENVELOPE-v1\0");
    hash.update(statement_digest(st)?);
    hash.update([stage as u8]);
    hash.update(relation_descriptor_digest(stage));
    Ok(hash.finalize().into())
}
pub fn master_conversion_statement(st: &Statement) -> Result<conversion::Statement, Error> {
    validate_statement(st)?;
    Ok(conversion::Statement {
        scope: conversion::Scope::full_tensor(st.run),
        roots: [
            root(st, Role::MasterFp32)?.clone(),
            root(st, Role::WeightBf16Expanded)?.clone(),
            root(st, Role::WeightE4m3fn)?.clone(),
        ],
    })
}
pub fn implemented_conversion_context(st: &Statement) -> Result<Vec<u8>, Error> {
    conversion::context(&master_conversion_statement(st)?).map_err(|_| Error::Conversion)
}
/// Actual arithmetic Program digests for implemented single-program stages.
/// Clipping/AdamW is a bundle: its norm/batch programs are reconstructed through
/// compiled_norm/compiled_optimizer. It has no single Program digest. Descriptor
/// hashes above must never be passed as arithmetic Program digests.
pub fn arithmetic_program_digest(stage: Stage) -> Result<Option<[u8; 32]>, Error> {
    let (program, _) = match stage {
        Stage::FreshDomainAndComputeState => {
            super::compiled_initial::approved().map_err(|_| Error::Conversion)?
        }
        Stage::MasterConversion => conversion::approved(&conversion::Scope::full_tensor([0; 32]))
            .map_err(|_| Error::Conversion)?,
        Stage::InputAndSeedQuantization => {
            super::compiled_input::approved().map_err(|_| Error::Conversion)?
        }
        Stage::ForwardDot => super::compiled_forward::approved().map_err(|_| Error::Conversion)?,
        Stage::SyntheticLoss => super::compiled_loss::approved().map_err(|_| Error::Conversion)?,
        Stage::CustomBackward => {
            super::compiled_backward::approved().map_err(|_| Error::Conversion)?
        }
        Stage::QuantizationStateOverwrite => {
            super::compiled_metadata::approved().map_err(|_| Error::Conversion)?
        }
        _ => return Ok(None),
    };
    Ok(Some(program.digest()))
}
/// Verify ONLY the full 512-master conversion extracted from this statement.
/// Passing this function does not establish any other stage or full-layer ZK.
pub fn verify_full_master_conversion(
    st: &Statement,
    proof: &conversion::Proof,
) -> Result<(), Error> {
    conversion::verify_full_tensor(&master_conversion_statement(st)?, proof)
        .map_err(|_| Error::Conversion)
}
/// A valid statement is not a proof. Each stage now has an arithmetic verifier,
/// but this statement-only API cannot accept a complete layer without packets.
pub fn verify_full_layer(st: &Statement) -> Result<(), Error> {
    validate_statement(st)?;
    Err(Error::ProofBundleRequired)
}

pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    wire::put_arr32(&mut out, &st.profile);
    wire::put_arr32(&mut out, &st.run);
    wire::put_arr32(&mut out, &st.relation_plan);
    for value in [st.m, st.k, st.n, st.boundaries.len()] {
        wire::put_usize(&mut out, value);
    }
    for boundary in &st.boundaries {
        out.push(boundary.role as u8);
        out.push(boundary.encoding as u8);
        wire::put_usize(&mut out, boundary.words);
        wire::put_usize(&mut out, boundary.root.variables);
        wire::put_bool(&mut out, boundary.root.commitment.hide);
        wire::put_arr32(&mut out, &boundary.root.commitment.root);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(bytes);
    if reader.take(8)? != MAGIC {
        return Err(WireError::BadFraming);
    }
    let profile = reader.arr32()?;
    let run = reader.arr32()?;
    let relation_plan = reader.arr32()?;
    let m = reader.usize()?;
    let k = reader.usize()?;
    let n = reader.usize()?;
    if reader.read_len()? != ROLE_COUNT {
        return Err(WireError::BadLength);
    }
    let mut boundaries = Vec::with_capacity(ROLE_COUNT);
    for role in ROLES {
        let spec = role_spec(role);
        if reader.u8()? != role as u8 || reader.u8()? != spec.encoding as u8 {
            return Err(WireError::NonCanonical);
        }
        let words = reader.usize()?;
        if words != spec.words {
            return Err(WireError::NonCanonical);
        }
        let variables = reader.usize()?;
        let hide = reader.bool()?;
        let digest = reader.arr32()?;
        boundaries.push(Boundary {
            role,
            encoding: spec.encoding,
            words,
            root: Root {
                variables,
                commitment: LigeroCommitment::with_hiding(digest, hide),
            },
        });
    }
    reader.finish()?;
    let st = Statement {
        profile,
        run,
        relation_plan,
        m,
        k,
        n,
        boundaries,
    };
    validate_statement(&st).map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
