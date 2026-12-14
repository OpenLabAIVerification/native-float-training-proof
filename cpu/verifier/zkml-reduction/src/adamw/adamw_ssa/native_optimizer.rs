//! Arithmetic compiler and approved native PCS boundary inventory. The existing
//! private FP32 recipe and two chained updates from zero moments are preserved.
//! Source F20 gradients, rounded FP32 gradients, raw FP32 masters/states and
//! execution proxies are DISTINCT proved representations. Masters are committed
//! as their exact 32-bit encodings; there is no F40 master restriction. Initial
//! and updated execution proxies are constrained from those same master words.
//! No SHA tensor bridge.
//! The existing recipe SHA commitment remains; this module itself is not a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdatedProxyKind {
    RepoFp8,
    GainF20Rne,
}
use super::learning_rate_policy::LearningRatePolicy;
use super::native_numeric::decode_public_dyadic;
use super::native_numeric::{PrivateDyadicWires, append_canonical_field, append_private_dyadic};
use super::private_recipe::{
    LogicalTensorChunk, PrivateRecipeCircuit, Recipe, compile_private_recipe_chunk_with_mode,
    execute_private_recipe_chunk,
};
use super::private_updated_shadow::{
    UpdatedShadowWires, append_updated_fp8_builder, append_updated_gain_builder,
    updated_fp8_shadow, updated_gain_proxy,
};
use super::{AdamwInput, B, Builder, CircuitError, RangeMode, Wire, WordWires};
use ark_ff::{Field, One, PrimeField};
use std::collections::HashMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBoundaryRepresentation {
    RawBinary32,
    ExactNumericalF20,
    SourceGradientF20,
    RepoFp8Field,
    GainF20RneField,
    ByteRange,
}
/// This inventory changes the *values* at the three master endpoints, not just
/// their labels. Enclosing protocols must version their statement/context before
/// accepting these roots; old F40 endpoint proofs are not interchangeable.
pub const NATIVE_OPTIMIZER_BOUNDARY_VERSION: &[u8] =
    b"raw-binary32-masters-with-initial-proxy-private-logup-gkr-lr-policy-v3";
pub const NATIVE_OPTIMIZER_BOUNDARY_ROLES: [&str; 15] = [
    "raw-m1",
    "raw-v1",
    "raw-m2",
    "raw-v2",
    "raw-w0",
    "numeric-rounded-g1",
    "numeric-rounded-g2",
    "raw-w1",
    "raw-w2",
    "proxy-w1",
    "proxy-w2",
    "source-gradient1-f20",
    "source-gradient2-f20",
    "proxy-w0",
    "range-bytes",
];
/// One canonical context for component, coordinate-chain and full-tensor
/// adapters. Raw master roots and execution-proxy carrier roots have different
/// meanings, so legacy F40 contexts must never be accepted for this inventory.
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
    let mut context = b"NATIVE-ADAMW-SSA-GKR-HANDOFF-v2\0".to_vec();
    context.extend(NATIVE_OPTIMIZER_BOUNDARY_VERSION);
    context.push(0);
    context.extend(b"masters-raw-binary32;execution-proxy-carrier;rounded-gradients-exact-F20;source-gradient-centered-F20\0");
    context.extend(profile);
    context.extend(run);
    context.extend(recipe_commitment);
    let policy_bytes = learning_rate_policy.canonical_bytes();
    context.extend((policy_bytes.len() as u64).to_le_bytes());
    context.extend(policy_bytes);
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
#[derive(Clone, Debug)]
pub struct NativeBoundaryGroup {
    pub role: &'static str,
    pub representation: NativeBoundaryRepresentation,
    /// Derive these indices from the approved compiler, never an untrusted map.
    pub wires: Vec<Wire>,
}
#[derive(Clone, Debug)]
pub struct NativeOptimizerCircuit {
    pub compiled: PrivateRecipeCircuit,
    pub groups: Vec<NativeBoundaryGroup>,
    pub initial_shadow: Vec<UpdatedShadowWires>,
    pub updated_shadows: [Vec<UpdatedShadowWires>; 2],
    pub gradient_source_decodes: [Vec<PrivateDyadicWires>; 2],
    pub chunk: LogicalTensorChunk,
    pub local_len: usize,
    pub proxy_kind: UpdatedProxyKind,
}
/// Rounded F20 source gradients retain their separate exact numerical image,
/// with a unique centered integer lift. This is not a master representation.
/// This changes no FP32 AdamW operation or input rounding rule.
pub fn binary32_to_gradient_f20(raw: u32) -> Result<u64, CircuitError> {
    let exponent = (raw >> 23) & 255;
    let fraction = raw & 0x7f_ffff;
    let magnitude = if exponent == 0 && fraction == 0 {
        0
    } else {
        if !(107..=169).contains(&exponent) {
            return Err(CircuitError::Arithmetic("exact gradient F20 domain"));
        }
        let m = (1u64 << 23) | fraction as u64;
        let shift = exponent as i32 - 130;
        if shift >= 0 {
            m << shift
        } else {
            let d = (-shift) as u32;
            if m & ((1u64 << d) - 1) != 0 {
                return Err(CircuitError::Arithmetic("gradient not exactly F20"));
            }
            m >> d
        }
    };
    if magnitude > super::native_numeric::MAX_CENTERED_MAGNITUDE {
        return Err(CircuitError::Arithmetic("gradient F20 centered bound"));
    }
    let x = B::from(magnitude) * B::from(1u64 << 20).inverse().unwrap();
    Ok((if raw >> 31 != 0 { -x } else { x }).into_bigint().0[0])
}
fn numerical_gradient_word(b: &mut Builder, raw: &WordWires) -> Wire {
    let exponent = (raw_value(b, raw) >> 23) & 255;
    let allowed: Vec<_> = std::iter::once(0).chain(107..=169).collect();
    let selectors: Vec<_> = allowed.iter().map(|&e| b.boolean(exponent == e)).collect();
    let one = b.constant(1);
    let sum = b.linear(selectors.iter().map(|&s| (s, B::one())).collect());
    b.equal(sum, one);
    let selected = b.linear(
        selectors
            .iter()
            .zip(&allowed)
            .map(|(&s, &e)| (s, B::from(e)))
            .collect(),
    );
    let actual = b.linear(
        raw.bits[23..31]
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    );
    b.equal(selected, actual);
    let fraction = b.linear(
        raw.bits[..23]
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    );
    {
        let left_value = b.c.linear_sum(vec![(selectors[0], B::one())]);
        let right_value = b.c.linear_sum(vec![(fraction, B::one())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let mut terms = vec![];
    for (&s, &e) in selectors.iter().zip(&allowed).skip(1) {
        let shift = e as i32 - 130;
        let candidate = if shift < 0 {
            let d = (-shift) as usize;
            let low = b.linear(
                raw.bits[..d]
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (w, B::from(1u64 << i)))
                    .collect(),
            );
            {
                let left_value = b.c.linear_sum(vec![(s, B::one())]);
                let right_value = b.c.linear_sum(vec![(low, B::one())]);
                let product = b.c.product(left_value, right_value);
                let expected = b.c.linear_sum(vec![]);
                b.c.assert_equal(product, expected);
            }
            let mut t = vec![(one, B::from(1u64 << (23 - d)))];
            t.extend((d..23).map(|i| (raw.bits[i], B::from(1u64 << (i - d)))));
            b.linear(t)
        } else {
            let shift = shift as usize;
            let mut t = vec![(one, B::from(1u64 << (23 + shift)))];
            t.extend((0..23).map(|i| (raw.bits[i], B::from(1u64 << (i + shift)))));
            b.linear(t)
        };
        terms.push((b.mul(s, candidate), B::one()));
    }
    let magnitude = b.linear(terms);
    let (bounded, _) = b.bits(b.value(magnitude), 63);
    b.equal(magnitude, bounded);
    let max = super::native_numeric::MAX_CENTERED_MAGNITUDE;
    let delta = (B::from(max) - b.c.witness[magnitude]).into_bigint().0[0];
    let (delta, _) = b.bits(delta, 63);
    let bound = b.linear(vec![(magnitude, B::one()), (delta, B::one())]);
    let limit = b.constant(max);
    b.equal(bound, limit);
    let signed = b.mul(raw.bits[31], magnitude);
    let inv = B::from(1u64 << 20).inverse().unwrap();
    b.linear(vec![(magnitude, inv), (signed, -B::from(2u64) * inv)])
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
#[allow(clippy::too_many_arguments)]
pub fn compile_native_optimizer(
    input: &AdamwInput,
    gradient_source_fields: &[Vec<u64>; 2],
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
        || input.gradients.iter().any(|v| v.len() != n)
        || gradient_source_fields.iter().any(|v| v.len() != n)
        || chunk.logical_tensor_len == 0
        || chunk
            .global_offset
            .checked_add(n)
            .is_none_or(|end| end > chunk.logical_tensor_len)
    {
        return Err(CircuitError::Shape);
    }
    // Fail-fast witness preparation, not a verifier acceptance condition.
    for step in 0..2 {
        for (&source, &raw) in gradient_source_fields[step]
            .iter()
            .zip(&input.gradients[step])
        {
            if decode_public_dyadic(source, 20)?.fp32_bits != raw {
                return Err(CircuitError::Arithmetic(
                    "native source gradient FP32 rounding",
                ));
            }
        }
    }
    let output = execute_private_recipe_chunk(input, recipe, chunk)?;
    if output.len() != 6 * n {
        return Err(CircuitError::Shape);
    }
    for &raw in input.gradients.iter().flatten() {
        binary32_to_gradient_f20(raw)?;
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
    let mut source_groups: [Vec<Wire>; 2] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut gradient_source_decodes: [Vec<PrivateDyadicWires>; 2] =
        std::array::from_fn(|_| Vec::with_capacity(n));
    for step in 0..2 {
        for local in 0..n {
            let source = append_canonical_field(&mut b, gradient_source_fields[step][local]);
            let decode = append_private_dyadic(
                &mut b,
                &inputs[(step + 1) * n + local],
                &source,
                gradient_source_fields[step][local],
            )?;
            source_groups[step].push(source.value);
            gradient_source_decodes[step].push(decode);
        }
    }
    let numerical_gradients: [Vec<Wire>; 2] = std::array::from_fn(|step| {
        inputs[(step + 1) * n..(step + 2) * n]
            .iter()
            .map(|raw| numerical_gradient_word(&mut b, raw))
            .collect()
    });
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
    for (role, wires) in ["numeric-rounded-g1", "numeric-rounded-g2"]
        .into_iter()
        .zip(numerical_gradients)
    {
        groups.push(group(role, R::ExactNumericalF20, wires));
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
    for (role, wires) in ["source-gradient1-f20", "source-gradient2-f20"]
        .into_iter()
        .zip(source_groups)
    {
        groups.push(group(role, R::SourceGradientF20, wires));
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
        gradient_source_decodes,
        chunk,
        local_len: n,
        proxy_kind,
    })
}

#[cfg(test)]
mod learning_rate_policy_tests {
    use super::super::private_recipe::recipe_commitment;
    use super::*;

    fn recipe() -> Recipe {
        Recipe {
            beta1: 0x3f000000,
            beta2: 0x3f000000,
            epsilon: 0x3a800000,
            weight_decay: 0x3c23d70a,
            learning_rates: [0x3a800000, 0x3a000000],
        }
    }
    fn compile(recipe: &Recipe, policy: &LearningRatePolicy) -> NativeOptimizerCircuit {
        let (run, profile, nonce) = ([2; 32], [3; 32], [7; 32]);
        compile_native_optimizer(
            &AdamwInput {
                weights: vec![0x2b000000],
                gradients: [vec![0], vec![0]],
            },
            &[vec![0], vec![0]],
            recipe,
            nonce,
            run,
            profile,
            recipe_commitment(recipe, nonce, run, profile),
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
            policy,
        )
        .unwrap()
    }

    #[test]
    fn policy_changes_approved_relation_and_context_without_changing_fp32_outputs() {
        let recipe = recipe();
        let broad = LearningRatePolicy::new([[0x39800000, 0x3b800000]; 2]).unwrap();
        let exact = LearningRatePolicy::new(recipe.learning_rates.map(|x| [x, x])).unwrap();
        let a = compile(&recipe, &broad);
        let b = compile(&recipe, &exact);
        a.compiled.circuit.check().unwrap();
        b.compiled.circuit.check().unwrap();
        let outputs = |c: &NativeOptimizerCircuit| {
            c.compiled
                .circuit
                .outputs
                .iter()
                .map(|w| c.compiled.circuit.witness[w.raw].into_bigint().0[0] as u32)
                .collect::<Vec<_>>()
        };
        let control = execute_private_recipe_chunk(
            &AdamwInput {
                weights: vec![0x2b000000],
                gradients: [vec![0], vec![0]],
            },
            &recipe,
            LogicalTensorChunk::full(1),
        )
        .unwrap();
        assert_eq!(outputs(&a), control);
        assert_eq!(outputs(&a), outputs(&b));
        let pa = &a.compiled.circuit.program;
        let pb = &b.compiled.circuit.program;
        assert_eq!(
            (pa.wires, pa.linear.len(), pa.mul.len()),
            (pb.wires, pb.linear.len(), pb.mul.len())
        );
        assert_ne!(pa.digest(), pb.digest());
        let ctx = |p: &LearningRatePolicy| {
            shared_context(
                "wq",
                LogicalTensorChunk::full(1),
                1,
                UpdatedProxyKind::RepoFp8,
                [2; 32],
                [3; 32],
                [4; 32],
                p,
            )
            .unwrap()
        };
        assert!(ctx(&broad).starts_with(b"NATIVE-ADAMW-SSA-GKR-HANDOFF-v2\0"));
        assert_ne!(ctx(&broad), ctx(&exact));
        let policy_bytes = broad.canonical_bytes();
        assert!(
            ctx(&broad)
                .windows(policy_bytes.len())
                .any(|w| w == policy_bytes.as_slice())
        );
    }

    #[test]
    fn out_of_policy_private_rates_compile_to_unsatisfied_gates_not_host_refusal() {
        let policy = LearningRatePolicy::new([[0x3a000000, 0x3a000000]; 2]).unwrap();
        // Canonical reconstruction intentionally uses dummy private settings;
        // they need not satisfy the approved bounds to reconstruct its graph.
        let mut dummy = recipe();
        dummy.learning_rates = [0x3a800000; 2];
        let c = compile(&dummy, &policy);
        assert!(c.compiled.circuit.check().is_err());
        dummy.learning_rates = [1; 2];
        let c = compile(&dummy, &policy);
        assert!(c.compiled.circuit.check().is_err());
    }
}

#[cfg(test)]
mod boundary_regression_tests {
    use super::super::private_recipe::recipe_commitment;
    use super::*;
    use ark_ff::Field;
    // Explicit DEVELOPMENT-only approval band; no production policy default.
    fn development_policy_for_test() -> LearningRatePolicy {
        LearningRatePolicy::new([[0x39800000, 0x3b800000]; 2]).unwrap()
    }
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0x3f666666,
            beta2: 0x3f733333,
            epsilon: 0x322bcc77,
            weight_decay: 0x3c23d70a,
            learning_rates: [0x3a83126f, 0x3a03126f],
        }
    }
    fn f20(m: i64) -> u64 {
        let v = if m < 0 {
            -B::from((-m) as u64)
        } else {
            B::from(m as u64)
        };
        (v * B::from(1u64 << 20).inverse().unwrap()).into_bigint().0[0]
    }
    fn input() -> AdamwInput {
        AdamwInput {
            weights: vec![0x3f800000],
            gradients: [vec![0x3a800000], vec![0xbb000000]],
        }
    }
    #[test]
    fn native_optimizer_actual_states_and_conversion_boundaries() {
        let input = input();
        let r = recipe();
        let nonce = [7; 32];
        let run = [2; 32];
        let profile = [3; 32];
        let digest = recipe_commitment(&r, nonce, run, profile);
        let mut result = compile_native_optimizer(
            &input,
            &[vec![f20(1024)], vec![f20(-2048)]],
            &r,
            nonce,
            run,
            profile,
            digest,
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
            &development_policy_for_test(),
        )
        .unwrap();
        result.compiled.circuit.check().unwrap();
        assert_eq!(result.groups.len(), NATIVE_OPTIMIZER_BOUNDARY_ROLES.len());
        assert!(
            result
                .groups
                .iter()
                .map(|g| g.role)
                .eq(NATIVE_OPTIMIZER_BOUNDARY_ROLES)
        );
        let expected =
            execute_private_recipe_chunk(&input, &r, LogicalTensorChunk::full(1)).unwrap();
        let outputs: Vec<_> = result
            .compiled
            .circuit
            .outputs
            .iter()
            .map(|w| result.compiled.circuit.witness[w.raw].into_bigint().0[0] as u32)
            .collect();
        assert_eq!(outputs, expected);
        for (group_index, word) in [
            (4, &result.compiled.circuit.inputs[0]),
            (7, &result.compiled.circuit.outputs[0]),
            (8, &result.compiled.circuit.outputs[3]),
        ] {
            assert_eq!(
                result.groups[group_index].representation,
                NativeBoundaryRepresentation::RawBinary32
            );
            assert_eq!(result.groups[group_index].wires, vec![word.raw]);
        }
        assert_eq!(result.initial_shadow.len(), 1);
        assert_eq!(
            result.initial_shadow[0].raw,
            result.compiled.circuit.inputs[0]
        );
        assert_eq!(
            result.groups[13].wires,
            vec![result.initial_shadow[0].proxy_field]
        );
        let selected: Vec<_> = NATIVE_OPTIMIZER_BOUNDARY_ROLES
            .iter()
            .map(|role| {
                result
                    .groups
                    .iter()
                    .find(|g| g.role == *role)
                    .unwrap()
                    .wires[0]
            })
            .collect();
        for wire in selected {
            let old = result.compiled.circuit.witness[wire];
            result.compiled.circuit.witness[wire] += B::one();
            assert!(result.compiled.circuit.check().is_err());
            result.compiled.circuit.witness[wire] = old;
        }
    }
    #[test]
    fn native_optimizer_bad_source_rounding_and_shapes_refuse() {
        let input = input();
        let r = recipe();
        let call = |sources: &[Vec<u64>; 2]| {
            compile_native_optimizer(
                &input,
                sources,
                &r,
                [0; 32],
                [0; 32],
                [0; 32],
                [0; 32],
                LogicalTensorChunk::full(1),
                UpdatedProxyKind::RepoFp8,
                &development_policy_for_test(),
            )
        };
        assert!(call(&[vec![], vec![f20(-2048)]]).is_err());
        assert!(call(&[vec![f20(2048)], vec![f20(-2048)]]).is_err());
        assert!(call(&[vec![18446744069414584321], vec![f20(-2048)]]).is_err());
    }
    #[test]
    fn native_optimizer_raw_words_preserve_every_bit_including_signed_zero() {
        for raw in [0, 0x8000_0000, 1, 0x8000_0001, 0x3dcc_cccd, 0x7f7f_ffff] {
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let word = b.word(raw);
            b.c.check().unwrap();
            assert_eq!(b.c.witness[word.raw], B::from(raw));
            for (i, &wire) in word.bits.iter().enumerate() {
                assert_eq!(b.c.witness[wire], B::from((raw >> i) & 1));
            }
            b.c.witness[word.raw] += B::one();
            assert!(b.c.check().is_err());
        }
    }
    #[test]
    fn native_optimizer_initial_and_updated_master_words_preserve_extreme_fp32_values() {
        let r = recipe();
        let (nonce, run, profile) = ([7; 32], [2; 32], [3; 32]);
        let digest = recipe_commitment(&r, nonce, run, profile);
        for kind in [UpdatedProxyKind::RepoFp8, UpdatedProxyKind::GainF20Rne] {
            let mut topology = None;
            let cases: &[u32] = if kind == UpdatedProxyKind::RepoFp8 {
                &[0x2b00_0000, 1, 0x7f7f_ffff]
            } else {
                &[0x2b00_0000, 1]
            };
            for &initial in cases {
                // Tiny, subnormal and largest-finite initial values remain
                // exact raw master words. Zero gradients isolate decay, while
                // execution proxies are independently proved conversions.
                let input = AdamwInput {
                    weights: vec![initial],
                    gradients: [vec![0], vec![0]],
                };
                let result = compile_native_optimizer(
                    &input,
                    &[vec![0], vec![0]],
                    &r,
                    nonce,
                    run,
                    profile,
                    digest,
                    LogicalTensorChunk::full(1),
                    kind,
                    &development_policy_for_test(),
                )
                .unwrap();
                result.compiled.circuit.check().unwrap();
                let expected =
                    execute_private_recipe_chunk(&input, &r, LogicalTensorChunk::full(1)).unwrap();
                let words = [initial, expected[0], expected[3]];
                for (index, raw) in [4, 7, 8].into_iter().zip(words) {
                    assert_eq!(
                        result.compiled.circuit.witness[result.groups[index].wires[0]],
                        B::from(raw)
                    );
                }
                if initial == 0x2b00_0000 {
                    assert_ne!(words[0], words[1]);
                    assert_ne!(words[1], words[2]);
                }
                for (index, raw) in [13, 9, 10].into_iter().zip(words) {
                    let proxy = match kind {
                        UpdatedProxyKind::RepoFp8 => updated_fp8_shadow(raw).unwrap().field_word,
                        UpdatedProxyKind::GainF20Rne => updated_gain_proxy(raw).unwrap(),
                    };
                    assert_eq!(
                        result.compiled.circuit.witness[result.groups[index].wires[0]],
                        B::from(proxy)
                    );
                }
                if let Some(ref expected) = topology {
                    assert_eq!(&result.compiled.circuit.program, expected);
                } else {
                    topology = Some(result.compiled.circuit.program.clone());
                }
                println!(
                    "RAW_MASTER_EXECUTOR kind={kind:?} words={words:08x?} operations={} wires={} groups={}",
                    (result.compiled.circuit.program.linear.len()
                        + result.compiled.circuit.program.mul.len()),
                    result.compiled.circuit.witness.len(),
                    result.groups.len()
                );
            }
        }
    }
    #[test]
    fn native_optimizer_shared_context_binds_representation_and_chunk_policy() {
        let chunk = LogicalTensorChunk {
            logical_tensor_len: 16,
            global_offset: 4,
        };
        let context = |parameter, chunk, len, kind, run, profile, digest| {
            shared_context(
                parameter,
                chunk,
                len,
                kind,
                run,
                profile,
                digest,
                &development_policy_for_test(),
            )
        };
        let base = context(
            "weight",
            chunk,
            4,
            UpdatedProxyKind::RepoFp8,
            [1; 32],
            [2; 32],
            [3; 32],
        )
        .unwrap();
        assert!(base.starts_with(b"NATIVE-ADAMW-SSA-GKR-HANDOFF-v2\0"));
        for changed in [
            context(
                "other",
                chunk,
                4,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [3; 32],
            ),
            context(
                "weight",
                LogicalTensorChunk {
                    global_offset: 0,
                    ..chunk
                },
                4,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [3; 32],
            ),
            context(
                "weight",
                chunk,
                3,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [3; 32],
            ),
            context(
                "weight",
                chunk,
                4,
                UpdatedProxyKind::GainF20Rne,
                [1; 32],
                [2; 32],
                [3; 32],
            ),
            context(
                "weight",
                chunk,
                4,
                UpdatedProxyKind::RepoFp8,
                [4; 32],
                [2; 32],
                [3; 32],
            ),
            context(
                "weight",
                chunk,
                4,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [4; 32],
                [3; 32],
            ),
            context(
                "weight",
                chunk,
                4,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [4; 32],
            ),
        ] {
            assert_ne!(base, changed.unwrap());
        }
        for parameter in ["", "not a role", "\0"] {
            assert!(
                context(
                    parameter,
                    chunk,
                    4,
                    UpdatedProxyKind::RepoFp8,
                    [1; 32],
                    [2; 32],
                    [3; 32]
                )
                .is_err()
            );
        }
        assert!(
            context(
                "weight",
                chunk,
                0,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [3; 32]
            )
            .is_err()
        );
        assert!(
            context(
                "weight",
                chunk,
                64,
                UpdatedProxyKind::RepoFp8,
                [1; 32],
                [2; 32],
                [3; 32]
            )
            .is_err()
        );
    }
    #[test]
    fn native_optimizer_gradient_f20_exact_domain_and_actual_bits() {
        let accepted = [
            0, 0x80000000, 0x35800000, 0xb5800000, 0x3f800000, 0xbf800000, 0x54fffffe, 0xd4fffffe,
        ];
        let mut topology = None;
        for raw in accepted {
            let expected = binary32_to_gradient_f20(raw).unwrap();
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let w = b.word(raw);
            let value = numerical_gradient_word(&mut b, &w);
            b.c.check().unwrap();
            assert_eq!(b.c.witness[value], B::from(expected));
            if let Some(ref t) = topology {
                assert_eq!(&b.c.program, t);
            } else {
                topology = Some(b.c.program.clone());
            }
            b.c.witness[value] += B::one();
            assert!(b.c.check().is_err());
        }
        for raw in [
            1, 0x35000000, 0x35800001, 0x55000000, 0xd5000000, 0x7f800000, 0x7fc00000,
        ] {
            assert!(binary32_to_gradient_f20(raw).is_err());
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let w = b.word(raw);
            numerical_gradient_word(&mut b, &w);
            assert!(b.c.check().is_err());
        }
    }
}
