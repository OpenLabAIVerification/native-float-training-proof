//! Raw-binary32-gradient AdamW boundary compiler for the IEEE CPU profile.
//!
//! Gradients, masters and moment states are exact binary32 WORDS. In particular,
//! raw-gradient1/2 are the SAME WordWires used by the two AdamW updates: this
//! profile performs no centered-field lift, no F20 source decoding and no
//! numerical-gradient image restriction. The preceding training proof must join
//! its actual IEEE gradient words to these endpoints; a field-gradient proof is
//! not interchangeable with this statement.
//!
//! Matrix and gain execution proxies remain the existing separately proved
//! conversions; they never replace the raw optimizer masters. Moments start at
//! +0 and powers at one, and there are exactly two updates. The low-level
//! compiler supplies witnesses/metadata, not a proof or an entropy guarantee.
//! The normal producer must retain its fresh secret recipe nonce and hiding PCS
//! allocations. No stock PyTorch/GPU binary equivalence is inferred here.
use super::learning_rate_policy::LearningRatePolicy;
pub use super::native_optimizer::UpdatedProxyKind;
use super::private_recipe::{
    LogicalTensorChunk, PrivateRecipeCircuit, Recipe, compile_private_recipe_chunk_with_mode,
    execute_private_recipe_chunk,
};
use super::private_updated_shadow::{
    UpdatedShadowWires, append_updated_fp8_builder, append_updated_gain_builder,
    updated_fp8_shadow, updated_gain_proxy,
};
use super::{AdamwInput, Builder, CircuitError, Program, RangeMode, Wire, WordWires};
use ark_ff::PrimeField;
use std::collections::HashMap;

pub const RAW_M1: usize = 0;
pub const RAW_V1: usize = 1;
pub const RAW_M2: usize = 2;
pub const RAW_V2: usize = 3;
pub const RAW_W0: usize = 4;
pub const RAW_GRADIENT1: usize = 5;
pub const RAW_GRADIENT2: usize = 6;
pub const RAW_W1: usize = 7;
pub const RAW_W2: usize = 8;
pub const PROXY_W1: usize = 9;
pub const PROXY_W2: usize = 10;
pub const PROXY_W0: usize = 11;
pub const RANGE_BYTES: usize = 12;
pub const BOUNDARY_GROUPS: usize = 13;
pub const NATIVE_OPTIMIZER_BOUNDARY_VERSION: &[u8] =
    b"raw-binary32-gradients-masters-moments-with-execution-proxies-v1";
pub const NATIVE_OPTIMIZER_BOUNDARY_ROLES: [&str; BOUNDARY_GROUPS] = [
    "raw-m1",
    "raw-v1",
    "raw-m2",
    "raw-v2",
    "raw-w0",
    "raw-gradient1",
    "raw-gradient2",
    "raw-w1",
    "raw-w2",
    "proxy-w1",
    "proxy-w2",
    "proxy-w0",
    "range-bytes",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBoundaryRepresentation {
    RawBinary32,
    RepoFp8Field,
    GainF20RneField,
    ByteRange,
}
#[derive(Clone, Debug)]
pub struct NativeBoundaryGroup {
    pub role: &'static str,
    pub representation: NativeBoundaryRepresentation,
    /// These maps must be independently rebuilt by the verifier.
    pub wires: Vec<Wire>,
}
#[derive(Clone, Debug)]
pub struct NativeOptimizerCircuit {
    pub compiled: PrivateRecipeCircuit,
    pub groups: Vec<NativeBoundaryGroup>,
    pub raw_masters: [Vec<WordWires>; 3],
    pub raw_gradients: [Vec<WordWires>; 2],
    pub initial_shadow: Vec<UpdatedShadowWires>,
    pub updated_shadows: [Vec<UpdatedShadowWires>; 2],
    pub chunk: LogicalTensorChunk,
    pub local_len: usize,
    pub proxy_kind: UpdatedProxyKind,
}
impl NativeOptimizerCircuit {
    pub fn approved_groups(&self) -> Vec<(String, Vec<Wire>)> {
        self.groups
            .iter()
            .map(|g| (g.role.to_owned(), g.wires.clone()))
            .collect()
    }
}
/// Versioned public identity: the raw-gradient mode cannot reuse the older
/// centered-field-gradient context or a root relabelled as a numerical tensor.
#[allow(clippy::too_many_arguments)]
pub fn shared_context(
    parameter: &str,
    chunk: LogicalTensorChunk,
    local_len: usize,
    proxy_kind: UpdatedProxyKind,
    run: [u8; 32],
    profile: [u8; 32],
    recipe_commitment: [u8; 32],
    learning_rate_policy: &LearningRatePolicy,
) -> Result<Vec<u8>, CircuitError> {
    if parameter.is_empty()
        || parameter.len() > 128
        || !parameter.bytes().all(|b| b.is_ascii_graphic())
        || !(1..=64).contains(&local_len)
        || chunk.logical_tensor_len == 0
        || chunk
            .global_offset
            .checked_add(local_len)
            .is_none_or(|end| end > chunk.logical_tensor_len)
    {
        return Err(CircuitError::Shape);
    }
    let mut context = b"NATIVE-ADAMW-SSA-GKR-RAW-GRADIENT-HANDOFF-v1\0".to_vec();
    context.extend(NATIVE_OPTIMIZER_BOUNDARY_VERSION);
    context.push(0);
    context.extend(b"gradients-raw-binary32;masters-moments-raw-binary32;execution-proxies-separate;two-updates;initial-moments-positive-zero;fp32-rne-gradual-underflow\0");
    context.extend(profile);
    context.extend(run);
    context.extend(recipe_commitment);
    let policy = learning_rate_policy.canonical_bytes();
    context.extend((policy.len() as u64).to_le_bytes());
    context.extend(policy);
    context.extend((parameter.len() as u64).to_le_bytes());
    context.extend(parameter.as_bytes());
    for n in [chunk.logical_tensor_len, chunk.global_offset, local_len] {
        context.extend((n as u64).to_le_bytes());
    }
    context.push(match proxy_kind {
        UpdatedProxyKind::RepoFp8 => 0,
        UpdatedProxyKind::GainF20Rne => 1,
    });
    Ok(context)
}
fn raw_value(b: &Builder, raw: &WordWires) -> u32 {
    b.c.witness[raw.raw].into_bigint().0[0] as u32
}
fn group(
    role: &'static str,
    representation: NativeBoundaryRepresentation,
    wires: Vec<Wire>,
) -> NativeBoundaryGroup {
    NativeBoundaryGroup {
        role,
        representation,
        wires,
    }
}
/// Compile the explicitly raw-gradient numerical profile. This deliberately
/// does not accept a field-source-gradient array, so no implicit field lift can
/// be mistaken for an IEEE gradient conversion. All actual operations reuse the
/// existing exact finite binary32 engine and its private recipe SHA relation.
#[allow(clippy::too_many_arguments)]
pub fn compile_native_optimizer(
    input: &AdamwInput,
    recipe: &Recipe,
    nonce: [u8; 32],
    run: [u8; 32],
    profile: [u8; 32],
    digest: [u8; 32],
    chunk: LogicalTensorChunk,
    proxy_kind: UpdatedProxyKind,
    learning_rate_policy: &LearningRatePolicy,
) -> Result<NativeOptimizerCircuit, CircuitError> {
    let n = input.weights.len();
    if !(1..=64).contains(&n)
        || input.gradients.iter().any(|g| g.len() != n)
        || chunk.logical_tensor_len == 0
        || chunk
            .global_offset
            .checked_add(n)
            .is_none_or(|end| end > chunk.logical_tensor_len)
    {
        return Err(CircuitError::Shape);
    }
    // Finite-domain witness preparation only; proof acceptance is the compiled
    // per-operation relation and mandatory byte membership, not this execution.
    let output = execute_private_recipe_chunk(input, recipe, chunk)?;
    if output.len() != 6 * n {
        return Err(CircuitError::Shape);
    }
    for &raw in input
        .weights
        .iter()
        .chain(output[..n].iter())
        .chain(output[3 * n..4 * n].iter())
    {
        match proxy_kind {
            UpdatedProxyKind::RepoFp8 => {
                updated_fp8_shadow(raw)?;
            }
            UpdatedProxyKind::GainF20Rne => {
                updated_gain_proxy(raw)?;
            }
        }
    }
    let mut compiled = compile_private_recipe_chunk_with_mode(
        input,
        recipe,
        nonce,
        run,
        profile,
        digest,
        chunk,
        RangeMode::ByteLookupGkr,
        learning_rate_policy,
    )?;
    let inputs = compiled.circuit.inputs.clone();
    let outputs = compiled.circuit.outputs.clone();
    if inputs.len() != 3 * n || outputs.len() != 6 * n {
        return Err(CircuitError::Shape);
    }
    let mut b = Builder {
        c: compiled.circuit,
        constants: HashMap::from([(1, 0)]),
        decoded: HashMap::new(),
        range_mode: RangeMode::ByteLookupGkr,
    };
    let raw_gradients = [inputs[n..2 * n].to_vec(), inputs[2 * n..3 * n].to_vec()];
    // These are the exact existing WordWires used by the AdamW operation
    // constraints. Neither numerical rescaling nor a new unconstrained copy is
    // introduced at the master boundary. All 32 bits, including signed zero,
    // survive; NaN/Inf and non-finite arithmetic remain outside the recipe.
    let master_words = [
        inputs[..n].to_vec(),
        outputs[..n].to_vec(),
        outputs[3 * n..4 * n].to_vec(),
    ];
    let mut initial_shadow = Vec::with_capacity(n);
    let mut updated_shadows: [Vec<UpdatedShadowWires>; 2] =
        std::array::from_fn(|_| Vec::with_capacity(n));
    for (step, words) in master_words.iter().enumerate() {
        for raw in words {
            let value = raw_value(&b, raw);
            let shadow = match proxy_kind {
                UpdatedProxyKind::RepoFp8 => {
                    let q = updated_fp8_shadow(value)?;
                    append_updated_fp8_builder(&mut b, raw, q.code, q.field_word)?
                }
                UpdatedProxyKind::GainF20Rne => {
                    append_updated_gain_builder(&mut b, raw, updated_gain_proxy(value)?)?
                }
            };
            if step == 0 {
                initial_shadow.push(shadow);
            } else {
                updated_shadows[step - 1].push(shadow);
            }
        }
    }
    use NativeBoundaryRepresentation as R;
    let mut groups = Vec::with_capacity(NATIVE_OPTIMIZER_BOUNDARY_ROLES.len());
    for (role, start) in [
        ("raw-m1", n),
        ("raw-v1", 2 * n),
        ("raw-m2", 4 * n),
        ("raw-v2", 5 * n),
    ] {
        groups.push(group(
            role,
            R::RawBinary32,
            outputs[start..start + n].iter().map(|w| w.raw).collect(),
        ));
    }
    groups.push(group(
        "raw-w0",
        R::RawBinary32,
        master_words[0].iter().map(|w| w.raw).collect(),
    ));
    for (role, words) in ["raw-gradient1", "raw-gradient2"]
        .into_iter()
        .zip(&raw_gradients)
    {
        groups.push(group(
            role,
            R::RawBinary32,
            words.iter().map(|w| w.raw).collect(),
        ));
    }
    for (role, words) in ["raw-w1", "raw-w2"].into_iter().zip(&master_words[1..]) {
        groups.push(group(
            role,
            R::RawBinary32,
            words.iter().map(|w| w.raw).collect(),
        ));
    }
    let representation = match proxy_kind {
        UpdatedProxyKind::RepoFp8 => R::RepoFp8Field,
        UpdatedProxyKind::GainF20Rne => R::GainF20RneField,
    };
    for (role, shadows) in ["proxy-w1", "proxy-w2"].into_iter().zip(&updated_shadows) {
        groups.push(group(
            role,
            representation,
            shadows.iter().map(|s| s.proxy_field).collect(),
        ));
    }
    groups.push(group(
        "proxy-w0",
        representation,
        initial_shadow.iter().map(|s| s.proxy_field).collect(),
    ));
    // One authenticated range column, with zeros supplied by the native layout.
    // Its membership is NOT enforced by the arithmetic gate checks alone.
    if b.c.program.byte_queries.is_empty()
        || b.c.program.byte_queries.len() > 1usize << super::MAX_PROGRAM_VARIABLES
    {
        return Err(CircuitError::Arithmetic("byte lookup packing capacity"));
    }
    groups.push(group(
        "range-bytes",
        R::ByteRange,
        b.c.program.byte_queries.clone(),
    ));
    debug_assert!(
        groups
            .iter()
            .map(|g| g.role)
            .eq(NATIVE_OPTIMIZER_BOUNDARY_ROLES)
    );
    compiled.circuit = b.c;
    Ok(NativeOptimizerCircuit {
        compiled,
        groups,
        initial_shadow,
        updated_shadows,
        raw_masters: master_words,
        raw_gradients,
        chunk,
        local_len: n,
        proxy_kind,
    })
}

/// Public authority for the NEW raw-gradient component. It never carries a
/// caller-selected program, witness, nonce or wire map. The current approved
/// backend packet remains one coordinate; the low-level numerical compiler's
/// larger host-assembly bound does not promise proof capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedOptimizer {
    pub parameter: String,
    pub local_len: usize,
    pub chunk: LogicalTensorChunk,
    pub proxy_kind: UpdatedProxyKind,
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
}
pub struct CanonicalTemplate {
    pub program: Program,
    pub groups: Vec<(String, Vec<Wire>)>,
    pub context: Vec<u8>,
}
impl ApprovedOptimizer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        parameter: &str,
        local_len: usize,
        chunk: LogicalTensorChunk,
        proxy_kind: UpdatedProxyKind,
        run: [u8; 32],
        profile: [u8; 32],
        recipe_commitment: [u8; 32],
        lr_policy: LearningRatePolicy,
    ) -> Result<Self, CircuitError> {
        let policy = Self {
            parameter: parameter.into(),
            local_len,
            chunk,
            proxy_kind,
            run,
            profile,
            recipe_commitment,
            lr_policy,
        };
        policy.context()?;
        Ok(policy)
    }
    pub fn context(&self) -> Result<Vec<u8>, CircuitError> {
        if self.local_len != 1 {
            return Err(CircuitError::Shape);
        }
        shared_context(
            &self.parameter,
            self.chunk,
            self.local_len,
            self.proxy_kind,
            self.run,
            self.profile,
            self.recipe_commitment,
            &self.lr_policy,
        )
    }
    /// Reconstruct only approved equations/maps. The dummy nonce and recipe do
    /// not open the approved digest; the resulting dummy assignment is discarded
    /// and must never be offered as a proof or acceptance condition.
    pub fn rebuild(&self) -> Result<CanonicalTemplate, CircuitError> {
        let context = self.context()?;
        let input = AdamwInput {
            weights: vec![1.0f32.to_bits(); self.local_len],
            gradients: [vec![0; self.local_len], vec![0; self.local_len]],
        };
        let bounds = self.lr_policy.bounds();
        let recipe = Recipe {
            beta1: 0x3f000000,
            beta2: 0x3f400000,
            epsilon: 0x3a800000,
            weight_decay: 0,
            learning_rates: [bounds[0][0], bounds[1][0]],
        };
        let compiled = compile_native_optimizer(
            &input,
            &recipe,
            [0; 32],
            self.run,
            self.profile,
            self.recipe_commitment,
            self.chunk,
            self.proxy_kind,
            &self.lr_policy,
        )?;
        if !compiled
            .groups
            .iter()
            .map(|g| g.role)
            .eq(NATIVE_OPTIMIZER_BOUNDARY_ROLES)
        {
            return Err(CircuitError::Shape);
        }
        let groups = compiled.approved_groups();
        let program = compiled.compiled.circuit.program;
        crate::adamw_ssa_gkr::trace_variables(&program).map_err(|_| CircuitError::Shape)?;
        Ok(CanonicalTemplate {
            program,
            groups,
            context,
        })
    }
}

#[cfg(test)]
mod tests {
    //! Host witness/constraint checks only. These tests generate no proofs and
    //! do not establish refinement of a Torch/GPU binary or a ZK theorem.
    use super::super::private_recipe::recipe_commitment;
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use ark_ff::One;

    const RUN: [u8; 32] = [0x22; 32];
    const PROFILE: [u8; 32] = [0x33; 32];
    const NONCE: [u8; 32] = [0xa7; 32];
    fn policy() -> LearningRatePolicy {
        // Explicit development fixture band; not a production-approved default.
        LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap()
    }
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0.5f32.to_bits(),
            beta2: 0.75f32.to_bits(),
            epsilon: 2.0f32.powi(-10).to_bits(),
            weight_decay: 0.01f32.to_bits(),
            learning_rates: [2.0f32.powi(-10).to_bits(), 2.0f32.powi(-11).to_bits()],
        }
    }
    fn compile_case(
        weight: u32,
        gradients: [u32; 2],
        kind: UpdatedProxyKind,
        chunk: LogicalTensorChunk,
    ) -> NativeOptimizerCircuit {
        let r = recipe();
        compile_native_optimizer(
            &AdamwInput {
                weights: vec![weight],
                gradients: gradients.map(|g| vec![g]),
            },
            &r,
            NONCE,
            RUN,
            PROFILE,
            recipe_commitment(&r, NONCE, RUN, PROFILE),
            chunk,
            kind,
            &policy(),
        )
        .unwrap()
    }
    fn word(c: &NativeOptimizerCircuit, wire: Wire) -> u32 {
        c.compiled.circuit.witness[wire].into_bigint().0[0] as u32
    }
    fn outputs(c: &NativeOptimizerCircuit) -> Vec<u32> {
        c.compiled
            .circuit
            .outputs
            .iter()
            .map(|w| word(c, w.raw))
            .collect()
    }
    fn r(x: f32) -> f32 {
        std::hint::black_box(x)
    }
    /// Independent native-f32 operation sequence, including explicit FMA versus
    /// separate multiply/add. This does not call the software-model executor.
    fn native_scalar(
        weight: u32,
        gradients: [u32; 2],
        recipe: &Recipe,
        chunk: LogicalTensorChunk,
    ) -> Vec<u32> {
        let beta1 = f32::from_bits(recipe.beta1);
        let beta2 = f32::from_bits(recipe.beta2);
        let omb1 = r(1.0 - beta1);
        let omb2 = r(1.0 - beta2);
        let epsilon = f32::from_bits(recipe.epsilon);
        let decay_rate = f32::from_bits(recipe.weight_decay);
        let mut beta1_power = 1.0f32;
        let mut beta2_power = 1.0f32;
        let mut w = f32::from_bits(weight);
        let mut m = 0.0f32;
        let mut v = 0.0f32;
        let separate = chunk.uses_separate_second_moment(0).unwrap();
        let mut out = Vec::new();
        for (step, g) in gradients.into_iter().enumerate() {
            let g = f32::from_bits(g);
            let lr = f32::from_bits(recipe.learning_rates[step]);
            beta1_power = r(beta1_power * beta1);
            beta2_power = r(beta2_power * beta2);
            let bc1 = r(1.0 - beta1_power);
            let bc2 = r(1.0 - beta2_power);
            let bias = bc2.sqrt();
            let negative_step = r((-lr) / bc1);
            let lr_wd = r(lr * decay_rate);
            let decay = r(1.0 - lr_wd);
            let wd = r(w * decay);
            let difference = r(g - m);
            m = omb1.mul_add(difference, m);
            let vd = r(v * beta2);
            let sg = r(omb2 * g);
            v = if separate {
                let product = r(sg * g);
                r(vd + product)
            } else {
                sg.mul_add(g, vd)
            };
            let root = v.sqrt();
            let corrected_root = r(root / bias);
            let denominator = r(corrected_root + epsilon);
            let scaled_moment = r(negative_step * m);
            let delta = r(scaled_moment / denominator);
            w = r(wd + delta);
            assert!(w.is_finite() && m.is_finite() && v.is_finite());
            out.extend([w.to_bits(), m.to_bits(), v.to_bits()]);
        }
        out
    }
    #[test]
    fn raw_gradients_match_native_f32_for_small_subnormal_signed_zero_and_both_variance_orders() {
        let cases = [
            (
                1.25f32.to_bits(),
                [1.0e-8f32.to_bits(), (-2.0e-10f32).to_bits()],
                LogicalTensorChunk::full(1),
            ),
            (1.25f32.to_bits(), [1, 2], LogicalTensorChunk::full(1)),
            (
                1.25f32.to_bits(),
                [0x007f_ffff, 0x0080_0000],
                LogicalTensorChunk::full(1),
            ),
            (0x8000_0000, [0x8000_0000, 0], LogicalTensorChunk::full(1)),
            (0, [0, 0x8000_0000], LogicalTensorChunk::full(1)),
            (
                1.25f32.to_bits(),
                [0.125f32.to_bits(), (-0.25f32).to_bits()],
                LogicalTensorChunk::full(16),
            ),
            (
                0x2b00_0000,
                [1.0e-8f32.to_bits(), (-1.0e-8f32).to_bits()],
                LogicalTensorChunk {
                    logical_tensor_len: 17,
                    global_offset: 16,
                },
            ),
        ];
        for kind in [UpdatedProxyKind::RepoFp8, UpdatedProxyKind::GainF20Rne] {
            for (weight, gradients, chunk) in cases {
                let c = compile_case(weight, gradients, kind, chunk);
                c.compiled.circuit.check().unwrap();
                assert_eq!(
                    outputs(&c),
                    native_scalar(weight, gradients, &recipe(), chunk)
                );
                assert_eq!(c.groups.len(), BOUNDARY_GROUPS);
                for (step, index) in [RAW_GRADIENT1, RAW_GRADIENT2].into_iter().enumerate() {
                    assert_eq!(
                        c.groups[index].wires,
                        vec![c.compiled.circuit.inputs[step + 1].raw]
                    );
                    assert_eq!(
                        c.raw_gradients[step],
                        vec![c.compiled.circuit.inputs[step + 1].clone()]
                    );
                    assert_eq!(word(&c, c.groups[index].wires[0]), gradients[step]);
                    assert_eq!(
                        c.groups[index].representation,
                        NativeBoundaryRepresentation::RawBinary32
                    );
                }
            }
        }
    }
    #[test]
    fn every_raw_boundary_and_byte_column_is_constrained() {
        let c = compile_case(
            1.25f32.to_bits(),
            [1.0e-8f32.to_bits(), (-0.25f32).to_bits()],
            UpdatedProxyKind::RepoFp8,
            LogicalTensorChunk::full(1),
        );
        c.compiled.circuit.check().unwrap();
        for group in &c.groups {
            let mut bad = c.compiled.circuit.clone();
            bad.witness[group.wires[0]] += B::one();
            assert!(
                bad.check().is_err(),
                "unconstrained raw-gradient boundary {}",
                group.role
            );
        }
        for step in 0..2 {
            let mut bad = c.compiled.circuit.clone();
            let raw = c.raw_gradients[step][0].raw;
            bad.witness[raw] = B::from((word(&c, raw) ^ 1) as u64);
            assert!(
                bad.check().is_err(),
                "one-ULP/low-bit altered gradient accepted"
            );
        }
        assert_eq!(c.groups[RAW_W0].wires[0], c.raw_masters[0][0].raw);
        assert_eq!(c.groups[RAW_W1].wires[0], c.raw_masters[1][0].raw);
        assert_eq!(c.groups[RAW_W2].wires[0], c.raw_masters[2][0].raw);
        assert_eq!(
            c.groups[RANGE_BYTES].wires,
            c.compiled.circuit.program.byte_queries
        );
        assert_eq!(
            c.groups.iter().map(|g| g.role).collect::<Vec<_>>(),
            NATIVE_OPTIMIZER_BOUNDARY_ROLES
        );
    }
    #[test]
    fn canonical_template_ignores_private_raw_words_recipe_and_nonce_values() {
        let r = recipe();
        let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
        let approved = ApprovedOptimizer::new(
            "norm-head-gain",
            1,
            LogicalTensorChunk::full(4),
            UpdatedProxyKind::GainF20Rne,
            RUN,
            PROFILE,
            digest,
            policy(),
        )
        .unwrap();
        let expected = approved.rebuild().unwrap();
        for gradients in [
            [1.0e-8f32.to_bits(), 1],
            [(-0.125f32).to_bits(), 0x8000_0000],
        ] {
            let real = compile_case(
                1.25f32.to_bits(),
                gradients,
                UpdatedProxyKind::GainF20Rne,
                LogicalTensorChunk::full(4),
            );
            real.compiled.circuit.check().unwrap();
            assert_eq!(real.compiled.circuit.program, expected.program);
            assert_eq!(real.approved_groups(), expected.groups);
        }
        // Dummy values are topology inputs only, not witnesses for the claimed
        // commitment. Its public context contains no nonce or gradient words.
        assert_eq!(expected.context, approved.context().unwrap());
        assert!(!expected.context.windows(NONCE.len()).any(|w| w == NONCE));
        assert!(
            expected
                .context
                .starts_with(b"NATIVE-ADAMW-SSA-GKR-RAW-GRADIENT-HANDOFF-v1\0")
        );
        assert!(
            !expected
                .context
                .windows(b"centered-F20".len())
                .any(|w| w == b"centered-F20")
        );
        let mut bad = approved.clone();
        bad.local_len = 2;
        assert!(bad.rebuild().is_err());
    }
    #[test]
    fn public_context_binds_every_policy_identity_and_proxy_kind() {
        let r = recipe();
        let approved = ApprovedOptimizer::new(
            "wq",
            1,
            LogicalTensorChunk::full(16),
            UpdatedProxyKind::RepoFp8,
            RUN,
            PROFILE,
            recipe_commitment(&r, NONCE, RUN, PROFILE),
            policy(),
        )
        .unwrap();
        let expected = approved.context().unwrap();
        let mut variants = vec![];
        let mut changed = approved.clone();
        changed.parameter = "wo".into();
        variants.push(changed);
        let mut changed = approved.clone();
        changed.chunk.global_offset = 1;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.chunk.logical_tensor_len = 17;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.proxy_kind = UpdatedProxyKind::GainF20Rne;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.run[0] ^= 1;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.profile[0] ^= 1;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.recipe_commitment[0] ^= 1;
        variants.push(changed);
        let mut changed = approved.clone();
        changed.lr_policy = LearningRatePolicy::new([[0x3980_0001, 0x3b80_0000]; 2]).unwrap();
        variants.push(changed);
        for changed in variants {
            assert_ne!(changed.context().unwrap(), expected);
        }
        assert!(
            shared_context(
                "",
                LogicalTensorChunk::full(1),
                1,
                UpdatedProxyKind::RepoFp8,
                RUN,
                PROFILE,
                [0; 32],
                &policy()
            )
            .is_err()
        );
        assert!(
            shared_context(
                "wq",
                LogicalTensorChunk {
                    logical_tensor_len: 1,
                    global_offset: 1
                },
                1,
                UpdatedProxyKind::RepoFp8,
                RUN,
                PROFILE,
                [0; 32],
                &policy()
            )
            .is_err()
        );
    }
    #[test]
    fn wrong_recipe_opening_or_rate_band_produces_unsatisfied_constraints() {
        let input = AdamwInput {
            weights: vec![1.25f32.to_bits()],
            gradients: [vec![1.0e-8f32.to_bits()], vec![1]],
        };
        let r = recipe();
        let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
        let wrong = compile_native_optimizer(
            &input,
            &r,
            [0x19; 32],
            RUN,
            PROFILE,
            digest,
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
            &policy(),
        )
        .unwrap();
        assert!(wrong.compiled.circuit.check().is_err());
        let mut out_of_band = r.clone();
        out_of_band.learning_rates[0] = 2.0f32.powi(-13).to_bits();
        let wrong = compile_native_optimizer(
            &input,
            &out_of_band,
            NONCE,
            RUN,
            PROFILE,
            recipe_commitment(&out_of_band, NONCE, RUN, PROFILE),
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
            &policy(),
        )
        .unwrap();
        assert!(wrong.compiled.circuit.check().is_err());
    }
    #[test]
    fn nonfinite_or_overflowing_arithmetic_and_out_of_domain_gain_proxies_reject() {
        let r = recipe();
        let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
        for raw in [0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f7f_ffff] {
            let result = compile_native_optimizer(
                &AdamwInput {
                    weights: vec![1.25f32.to_bits()],
                    gradients: [vec![raw], vec![0]],
                },
                &r,
                NONCE,
                RUN,
                PROFILE,
                digest,
                LogicalTensorChunk::full(1),
                UpdatedProxyKind::RepoFp8,
                &policy(),
            );
            assert!(
                result.is_err(),
                "nonfinite/overflow gradient admitted {raw:08x}"
            );
        }
        assert!(
            compile_native_optimizer(
                &AdamwInput {
                    weights: vec![2048.0f32.to_bits()],
                    gradients: [vec![0], vec![0]]
                },
                &r,
                NONCE,
                RUN,
                PROFILE,
                digest,
                LogicalTensorChunk::full(1),
                UpdatedProxyKind::GainF20Rne,
                &policy()
            )
            .is_err()
        );
    }
}
