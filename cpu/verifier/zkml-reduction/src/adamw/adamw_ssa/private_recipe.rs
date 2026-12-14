//! Private-recipe extension of the standalone CPU AdamW component.
//!
//! This is a NEW numerical profile: six primitive binary32 settings are private
//! witnesses, and every derived coefficient is computed with constrained FP32
//! operations. It is not the legacy v1 profile's precomputed binary64 constants
//! and makes no claim of equivalence to a stock PyTorch or GPU implementation.
//! There are exactly two steps, initial moments are +0, and beta powers start at
//! one. The public step counters are therefore 0 -> 1 -> 2. Only the learning
//! rate may differ between these two steps; all settings apply to every element
//! of one public-length logical tensor.

use super::learning_rate_policy::{self, LearningRatePolicy};
use super::{
    AdamwInput, B, Builder, Circuit, CircuitError, Op, RangeMode, Wire, WordWires, reference,
};
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const COMMITMENT_DOMAIN: &[u8] = b"OP3-PRIVATE-ADAMW-RECIPE-v2\0";
const ONE: u32 = 0x3f80_0000;

/// Public location of a contiguous component inside ONE logical parameter
/// tensor. The second-moment vector prefix belongs to that tensor, not to the
/// proof chunk or a concatenation of unrelated parameter tensors.
///
/// This arithmetic metadata is not an authentication mechanism. The enclosing
/// approved statement/profile MUST bind the canonical parameter identity,
/// logical layout, `logical_tensor_len`, `global_offset`, and local length, and
/// must privately join the chunk's values to the corresponding producer and
/// state commitments. A recipe commitment alone does not establish those joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalTensorChunk {
    pub logical_tensor_len: usize,
    pub global_offset: usize,
}

impl LogicalTensorChunk {
    pub fn full(logical_tensor_len: usize) -> Self {
        Self {
            logical_tensor_len,
            global_offset: 0,
        }
    }

    fn validate(self, local_len: usize) -> Result<(), CircuitError> {
        let end = self
            .global_offset
            .checked_add(local_len)
            .ok_or(CircuitError::Shape)?;
        if self.logical_tensor_len == 0
            || !(1..=64).contains(&local_len)
            || end > self.logical_tensor_len
        {
            return Err(CircuitError::Shape);
        }
        Ok(())
    }

    /// Numerical operation selection for a validated local coordinate. The
    /// prefix is rounded down to a multiple of sixteen in the LOGICAL tensor.
    pub fn uses_separate_second_moment(self, local_index: usize) -> Result<bool, CircuitError> {
        let global_index = self
            .global_offset
            .checked_add(local_index)
            .ok_or(CircuitError::Shape)?;
        if global_index >= self.logical_tensor_len {
            return Err(CircuitError::Shape);
        }
        Ok(global_index < 16 * (self.logical_tensor_len / 16))
    }
}

/// Raw IEEE binary32 encodings, not host floating-point arguments. The public
/// mathematical domain requires beta1/beta2 in [+0,1), weight_decay in [+0,1],
/// and epsilon and both learning rates in (0,1]. Production proof compilation
/// additionally enforces the explicitly approved per-update LR bounds. Every
/// setting has sign bit zero; -0, NaNs and
/// infinities are forbidden. Further finite-domain restrictions are enforced by
/// every numerical operation, including rejection of non-finite results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub beta1: u32,
    pub beta2: u32,
    pub epsilon: u32,
    pub weight_decay: u32,
    pub learning_rates: [u32; 2],
}

impl Recipe {
    /// This exact order is shared by commitment serialization and witness wires.
    pub fn words(&self) -> [u32; 6] {
        [
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
            self.learning_rates[0],
            self.learning_rates[1],
        ]
    }
}

#[derive(Clone, Debug)]
pub struct StepCoefficientWires {
    pub beta1_power: WordWires,
    pub beta2_power: WordWires,
    pub bc1: WordWires,
    pub bc2: WordWires,
    pub bias_sqrt: WordWires,
    pub negative_step_size: WordWires,
    pub decay_multiplier: WordWires,
}

/// Secret wire locations are exposed for witness assembly and adversarial tests;
/// callers must not serialize them or their values as public metadata. The
/// canonical input/output ordering in `circuit` is unchanged from v1.
#[derive(Clone, Debug)]
pub struct PrivateRecipeCircuit {
    pub circuit: Circuit,
    pub recipe_wires: [WordWires; 6],
    pub nonce_wires: [[Wire; 8]; 32],
    pub omb1: WordWires,
    pub omb2: WordWires,
    pub coefficients: [StepCoefficientWires; 2],
    pub recipe_commitment: [u8; 32],
}

fn public_header(profile_hash: [u8; 32], run_id: [u8; 32]) -> Vec<u8> {
    let mut header = COMMITMENT_DOMAIN.to_vec();
    header.extend(profile_hash);
    header.extend(run_id);
    header
}

/// Witness helper only. Soundness relies on the constrained SHA256 computation
/// below, not on trusting this host digest. A fresh unpredictable 32-byte nonce
/// is required to hide a low-entropy recipe; never export that nonce.
pub fn recipe_commitment(
    recipe: &Recipe,
    nonce: [u8; 32],
    run_id: [u8; 32],
    profile_hash: [u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(public_header(profile_hash, run_id));
    for word in recipe.words() {
        h.update(word.to_le_bytes());
    }
    h.update(nonce);
    h.finalize().into()
}

/// Constrain the policy using the raw encoding's monotonic ordering for positive
/// floats. `raw + delta = limit` is an integer equality below 2^33 < p, and delta
/// is constrained to 32 bits, so an out-of-range encoding cannot wrap the field.
/// The witnesses are deliberately still allocated for an invalid supplied word:
/// this policy is enforced by the typed gate program, not merely a host check.
fn constrain_setting(b: &mut Builder, word: &WordWires, limit: u32, nonzero: bool) {
    b.assert_zero(word.bits[31]);
    let delta = (limit.wrapping_sub(b.value(word.raw) as u32)) as u64;
    let delta = b.bits(delta, 32).0;
    {
        let left_value = b.c.linear_sum(vec![
            (word.raw, B::one()),
            (delta, B::one()),
            (0, -B::from(limit as u64)),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    if nonzero {
        let z = b.is_zero(word.raw);
        b.assert_zero(z);
    }
}

fn allocate_recipe(b: &mut Builder, recipe: &Recipe) -> [WordWires; 6] {
    let words = recipe.words().map(|raw| b.word(raw));
    for (i, word) in words.iter().enumerate() {
        let limit = if i < 2 { ONE - 1 } else { ONE };
        constrain_setting(b, word, limit, i == 2 || i >= 4);
    }
    words
}

/// Exact sign inversion. It requires no floating-point rounding and remains
/// constrained even when the numerical executor receives a malicious witness.
fn negate(b: &mut Builder, input: &WordWires) -> WordWires {
    let output = b.word((b.value(input.raw) as u32) ^ 0x8000_0000);
    for i in 0..31 {
        b.equal(output.bits[i], input.bits[i]);
    }
    let sign = b.not(input.bits[31]);
    b.equal(output.bits[31], sign);
    output
}

fn append_commitment(
    b: &mut Builder,
    words: &[WordWires; 6],
    nonce: [u8; 32],
    run_id: [u8; 32],
    profile_hash: [u8; 32],
    expected_digest: [u8; 32],
) -> Result<[[Wire; 8]; 32], CircuitError> {
    use crate::adamw_ssa_sha256::{ShaInputBit, constrain_sha256_bits};
    let mut bytes: Vec<[ShaInputBit; 8]> = public_header(profile_hash, run_id)
        .iter()
        .map(|&byte| std::array::from_fn(|i| ShaInputBit::Constant((byte >> i) & 1 == 1)))
        .collect();
    for word in words {
        for j in 0..4 {
            bytes.push(std::array::from_fn(|i| {
                ShaInputBit::Private(word.bits[8 * j + i])
            }));
        }
    }
    let nonce_wires =
        std::array::from_fn(|j| std::array::from_fn(|i| b.boolean((nonce[j] >> i) & 1 == 1)));
    for byte in &nonce_wires {
        bytes.push(byte.map(ShaInputBit::Private));
    }
    let digest = constrain_sha256_bits(&mut b.c, &bytes)
        .map_err(|_| CircuitError::Arithmetic("private recipe SHA256"))?;
    for (j, byte) in digest.iter().enumerate() {
        for (i, &wire) in byte.iter().enumerate() {
            let expected = b.constant(((expected_digest[j] >> i) & 1) as u64);
            b.equal(wire, expected);
        }
    }
    Ok(nonce_wires)
}

/// Standalone mathematical-domain control, not a production approval policy.
/// Compile a complete two-update private-recipe component. Its topology depends
/// on public N, profile hash, run identity and expected commitment only, never on
/// private data/settings/nonce. The expected digest is bound by constraints; a
/// mismatched digest returns an unsatisfied circuit rather than a host refusal.
/// Public approval must bind the exact profile hash and canonical template.
pub fn compile_private_recipe(
    input: &AdamwInput,
    recipe: &Recipe,
    nonce: [u8; 32],
    run_id: [u8; 32],
    profile_hash: [u8; 32],
    expected_digest: [u8; 32],
) -> Result<PrivateRecipeCircuit, CircuitError> {
    compile_private_recipe_chunk(
        input,
        recipe,
        nonce,
        run_id,
        profile_hash,
        expected_digest,
        LogicalTensorChunk::full(input.weights.len()),
    )
}

/// Standalone mathematical-domain control, not the normal production compiler.
/// Compile a contiguous chunk while preserving its logical tensor's arithmetic
/// choices. Public tensor identity/layout/chunk binding and private value joins
/// remain obligations of the enclosing construction; see [`LogicalTensorChunk`].
/// Initial moments and beta powers still start at +0 and one respectively, with
/// exactly two updates. This does not implement arbitrary optimizer-state input.
pub fn compile_private_recipe_chunk(
    input: &AdamwInput,
    recipe: &Recipe,
    nonce: [u8; 32],
    run_id: [u8; 32],
    profile_hash: [u8; 32],
    expected_digest: [u8; 32],
    chunk: LogicalTensorChunk,
) -> Result<PrivateRecipeCircuit, CircuitError> {
    compile_private_recipe_chunk_with_mode(
        input,
        recipe,
        nonce,
        run_id,
        profile_hash,
        expected_digest,
        chunk,
        RangeMode::ByteLookupGkr,
        &LearningRatePolicy::mathematical_domain_controls(),
    )
}

/// The numerical relation is unchanged; byte lookup mode adds mandatory
/// private membership obligations consumed by the composed native verifier.
/// The caller must supply the approved public learning-rate policy explicitly.
#[allow(clippy::too_many_arguments)]
pub fn compile_private_recipe_chunk_with_mode(
    input: &AdamwInput,
    recipe: &Recipe,
    nonce: [u8; 32],
    run_id: [u8; 32],
    profile_hash: [u8; 32],
    expected_digest: [u8; 32],
    chunk: LogicalTensorChunk,
    range_mode: RangeMode,
    learning_rate_policy: &LearningRatePolicy,
) -> Result<PrivateRecipeCircuit, CircuitError> {
    let n = input.weights.len();
    chunk.validate(n)?;
    if input.gradients.iter().any(|g| g.len() != n) {
        return Err(CircuitError::Shape);
    }
    let mut b = Builder::new_with_range_mode(range_mode);
    let recipe_wires = allocate_recipe(&mut b, recipe);
    learning_rate_policy::constrain(
        &mut b,
        [&recipe_wires[4], &recipe_wires[5]],
        learning_rate_policy,
    );
    let nonce_wires = append_commitment(
        &mut b,
        &recipe_wires,
        nonce,
        run_id,
        profile_hash,
        expected_digest,
    )?;
    let mut w = input
        .weights
        .iter()
        .map(|&raw| b.word(raw))
        .collect::<Vec<_>>();
    let gs = input
        .gradients
        .iter()
        .map(|g| g.iter().map(|&raw| b.word(raw)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    b.c.inputs.extend(w.iter().cloned());
    for g in &gs {
        b.c.inputs.extend(g.iter().cloned());
    }
    let zero = b.const_word(0);
    let one = b.const_word(ONE);
    let mut m = vec![zero.clone(); n];
    let mut v = vec![zero; n];
    let one_minus_beta1 = b.op(Op::Sub, &one, Some(&recipe_wires[0]), None)?;
    let one_minus_beta2 = b.op(Op::Sub, &one, Some(&recipe_wires[1]), None)?;
    let mut beta1_power = one.clone();
    let mut beta2_power = one.clone();
    let mut coefficients = Vec::with_capacity(2);
    for step in 0..2 {
        beta1_power = b.op(Op::Mul, &beta1_power, Some(&recipe_wires[0]), None)?;
        beta2_power = b.op(Op::Mul, &beta2_power, Some(&recipe_wires[1]), None)?;
        let bc1 = b.op(Op::Sub, &one, Some(&beta1_power), None)?;
        let bc2 = b.op(Op::Sub, &one, Some(&beta2_power), None)?;
        let bias = b.op(Op::Sqrt, &bc2, None, None)?;
        let neg_lr = negate(&mut b, &recipe_wires[4 + step]);
        let negstep = b.op(Op::Div, &neg_lr, Some(&bc1), None)?;
        let lr_wd = b.op(
            Op::Mul,
            &recipe_wires[4 + step],
            Some(&recipe_wires[3]),
            None,
        )?;
        let decay = b.op(Op::Sub, &one, Some(&lr_wd), None)?;
        let mut wn = Vec::with_capacity(n);
        let mut mn = Vec::with_capacity(n);
        let mut vn = Vec::with_capacity(n);
        for i in 0..n {
            let g = &gs[step][i];
            let wd = b.op(Op::Mul, &w[i], Some(&decay), None)?;
            let d = b.op(Op::Sub, g, Some(&m[i]), None)?;
            let mi = b.op(Op::Fma, &one_minus_beta1, Some(&d), Some(&m[i]))?;
            let vd = b.op(Op::Mul, &v[i], Some(&recipe_wires[1]), None)?;
            let sg = b.op(Op::Mul, &one_minus_beta2, Some(g), None)?;
            let vi = if chunk.uses_separate_second_moment(i)? {
                let p = b.op(Op::Mul, &sg, Some(g), None)?;
                b.op(Op::Add, &vd, Some(&p), None)?
            } else {
                b.op(Op::Fma, &sg, Some(g), Some(&vd))?
            };
            let root = b.op(Op::Sqrt, &vi, None, None)?;
            let bs = b.op(Op::Div, &root, Some(&bias), None)?;
            let denom = b.op(Op::Add, &bs, Some(&recipe_wires[2]), None)?;
            let sm = b.op(Op::Mul, &negstep, Some(&mi), None)?;
            let dw = b.op(Op::Div, &sm, Some(&denom), None)?;
            let wi = b.op(Op::Add, &wd, Some(&dw), None)?;
            wn.push(wi);
            mn.push(mi);
            vn.push(vi);
        }
        b.c.outputs.extend(wn.iter().cloned());
        b.c.outputs.extend(mn.iter().cloned());
        b.c.outputs.extend(vn.iter().cloned());
        w = wn;
        m = mn;
        v = vn;
        coefficients.push(StepCoefficientWires {
            beta1_power: beta1_power.clone(),
            beta2_power: beta2_power.clone(),
            bc1,
            bc2,
            bias_sqrt: bias,
            negative_step_size: negstep,
            decay_multiplier: decay,
        });
    }
    Ok(PrivateRecipeCircuit {
        circuit: b.c,
        recipe_wires,
        nonce_wires,
        omb1: one_minus_beta1,
        omb2: one_minus_beta2,
        coefficients: coefficients.try_into().unwrap(),
        recipe_commitment: expected_digest,
    })
}

/// Integer-only witness/executor helper for the NEW v2 relation. This is useful
/// for export tooling; it is neither a proof nor an independent correctness test.
/// Returns w1,m1,v1,w2,m2,v2 in the canonical logical tensor order.
pub fn execute_private_recipe(
    input: &AdamwInput,
    recipe: &Recipe,
) -> Result<Vec<u32>, CircuitError> {
    execute_private_recipe_chunk(input, recipe, LogicalTensorChunk::full(input.weights.len()))
}

/// Integer-only executor for [`compile_private_recipe_chunk`]. The output order
/// is w1,m1,v1,w2,m2,v2 for this chunk. It is not a proof or a native refinement.
pub fn execute_private_recipe_chunk(
    input: &AdamwInput,
    recipe: &Recipe,
    chunk: LogicalTensorChunk,
) -> Result<Vec<u32>, CircuitError> {
    let n = input.weights.len();
    chunk.validate(n)?;
    if input.gradients.iter().any(|g| g.len() != n) {
        return Err(CircuitError::Shape);
    }
    for (i, raw) in recipe.words().into_iter().enumerate() {
        let limit = if i < 2 { ONE - 1 } else { ONE };
        if raw > limit || ((i == 2 || i >= 4) && raw == 0) {
            return Err(CircuitError::Arithmetic("private recipe domain"));
        }
    }
    let map = |_| CircuitError::Arithmetic("private recipe reference");
    let omb1 = reference::f32_sub(ONE, recipe.beta1).map_err(map)?;
    let omb2 = reference::f32_sub(ONE, recipe.beta2).map_err(map)?;
    let mut p1 = ONE;
    let mut p2 = ONE;
    let mut w = input.weights.clone();
    let mut m = vec![0; n];
    let mut v = vec![0; n];
    let mut output = Vec::with_capacity(6 * n);
    for step in 0..2 {
        p1 = reference::f32_mul(p1, recipe.beta1).map_err(map)?;
        p2 = reference::f32_mul(p2, recipe.beta2).map_err(map)?;
        let bc1 = reference::f32_sub(ONE, p1).map_err(map)?;
        let bc2 = reference::f32_sub(ONE, p2).map_err(map)?;
        let bias = reference::f32_sqrt(bc2).map_err(map)?;
        let negstep =
            reference::f32_div(recipe.learning_rates[step] ^ 0x8000_0000, bc1).map_err(map)?;
        let decay = reference::f32_sub(
            ONE,
            reference::f32_mul(recipe.learning_rates[step], recipe.weight_decay).map_err(map)?,
        )
        .map_err(map)?;
        for i in 0..n {
            let g = input.gradients[step][i];
            let wd = reference::f32_mul(w[i], decay).map_err(map)?;
            let d = reference::f32_sub(g, m[i]).map_err(map)?;
            let mi = reference::f32_fma(omb1, d, m[i]).map_err(map)?;
            let vd = reference::f32_mul(v[i], recipe.beta2).map_err(map)?;
            let sg = reference::f32_mul(omb2, g).map_err(map)?;
            let vi = if chunk.uses_separate_second_moment(i)? {
                reference::f32_add(vd, reference::f32_mul(sg, g).map_err(map)?).map_err(map)?
            } else {
                reference::f32_fma(sg, g, vd).map_err(map)?
            };
            let root = reference::f32_sqrt(vi).map_err(map)?;
            let bs = reference::f32_div(root, bias).map_err(map)?;
            let denom = reference::f32_add(bs, recipe.epsilon).map_err(map)?;
            let sm = reference::f32_mul(negstep, mi).map_err(map)?;
            let dw = reference::f32_div(sm, denom).map_err(map)?;
            w[i] = reference::f32_add(wd, dw).map_err(map)?;
            m[i] = mi;
            v[i] = vi;
        }
        output.extend(&w);
        output.extend(&m);
        output.extend(&v);
    }
    Ok(output)
}

/// Independent host-only oracle for declassified regression fixtures. Each
/// nonfused operation has an explicit runtime rounding barrier; mul_add is used
/// only where the declared recipe requires a single fused rounding. This does
/// not call the circuit's software reference and is not a GPU-refinement proof.
#[cfg(test)]
pub(super) fn native_recipe_oracle(
    input: &AdamwInput,
    recipe: &Recipe,
    chunk: LogicalTensorChunk,
) -> Vec<u32> {
    use std::hint::black_box as runtime;
    let decode = |raw| runtime(f32::from_bits(raw));
    let beta1 = decode(recipe.beta1);
    let beta2 = decode(recipe.beta2);
    let epsilon = decode(recipe.epsilon);
    let decay_rate = decode(recipe.weight_decay);
    let one_minus_beta1 = runtime(1.0f32 - beta1);
    let one_minus_beta2 = runtime(1.0f32 - beta2);
    let mut weights: Vec<f32> = input.weights.iter().copied().map(decode).collect();
    let mut moments = vec![0.0f32; weights.len()];
    let mut squares = vec![0.0f32; weights.len()];
    let mut beta1_power = 1.0f32;
    let mut beta2_power = 1.0f32;
    let mut result = Vec::with_capacity(6 * weights.len());
    let prefix_end = chunk.logical_tensor_len - chunk.logical_tensor_len % 16;
    for step in 0..2 {
        let rate = decode(recipe.learning_rates[step]);
        beta1_power = runtime(beta1_power * beta1);
        beta2_power = runtime(beta2_power * beta2);
        let correction1 = runtime(1.0f32 - beta1_power);
        let correction2 = runtime(1.0f32 - beta2_power);
        let bias_sqrt = runtime(correction2.sqrt());
        let negative_step = runtime(runtime(-rate) / correction1);
        let lr_decay = runtime(rate * decay_rate);
        let decay = runtime(1.0f32 - lr_decay);
        for i in 0..weights.len() {
            let gradient = decode(input.gradients[step][i]);
            let decayed_weight = runtime(weights[i] * decay);
            let difference = runtime(gradient - moments[i]);
            let next_moment = runtime(one_minus_beta1.mul_add(difference, moments[i]));
            let old_square = runtime(squares[i] * beta2);
            let scaled_gradient = runtime(one_minus_beta2 * gradient);
            let next_square = if chunk.global_offset + i < prefix_end {
                let product = runtime(scaled_gradient * gradient);
                runtime(old_square + product)
            } else {
                runtime(scaled_gradient.mul_add(gradient, old_square))
            };
            let square_root = runtime(next_square.sqrt());
            let corrected_root = runtime(square_root / bias_sqrt);
            let denominator = runtime(corrected_root + epsilon);
            let scaled_moment = runtime(negative_step * next_moment);
            let delta = runtime(scaled_moment / denominator);
            weights[i] = runtime(decayed_weight + delta);
            moments[i] = next_moment;
            squares[i] = next_square;
        }
        for values in [&weights, &moments, &squares] {
            result.extend(values.iter().map(|value| value.to_bits()));
        }
    }
    result
}

// All private values in these host-only regression fixtures are declassified.
#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{PrimeField, Zero};

    fn recipe() -> Recipe {
        Recipe {
            beta1: 0x3f66_6666,
            beta2: 0x3f73_3333,
            epsilon: 0x322b_cc77,
            weight_decay: 0x3c23_d70a,
            learning_rates: [0x3a83_126f, 0x3a03_126f],
        }
    }
    fn input() -> AdamwInput {
        AdamwInput {
            weights: vec![0x3f80_0000],
            gradients: [vec![0x3a83_126f], vec![0xba83_126f]],
        }
    }
    fn compile(r: &Recipe, nonce: [u8; 32], expected: Option<[u8; 32]>) -> PrivateRecipeCircuit {
        let run = [0x52; 32];
        let profile = [0x21; 32];
        let digest = expected.unwrap_or_else(|| recipe_commitment(r, nonce, run, profile));
        compile_private_recipe_chunk_with_mode(
            &input(),
            r,
            nonce,
            run,
            profile,
            digest,
            LogicalTensorChunk::full(1),
            RangeMode::ByteLookupGkr,
            &LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap(),
        )
        .unwrap()
    }
    fn replace(c: &mut Circuit, w: &WordWires, raw: u32) {
        c.witness[w.raw] = B::from(raw as u64);
        for i in 0..32 {
            c.witness[w.bits[i]] = B::from(((raw >> i) & 1) as u64);
        }
    }
    #[test]
    fn private_recipe_complete_graph_and_secret_independent_shape() {
        let r = recipe();
        let a = compile(&r, [0x11; 32], None);
        a.circuit.check().unwrap();
        let actual: Vec<_> = a
            .circuit
            .outputs
            .iter()
            .map(|w| a.circuit.witness[w.raw].into_bigint().0[0] as u32)
            .collect();
        assert_eq!(
            actual,
            native_recipe_oracle(&input(), &r, LogicalTensorChunk::full(1))
        );
        let mut other = r.clone();
        other.beta1 = 0x3f00_0000;
        other.beta2 = 0x3f40_0000;
        other.epsilon = 0x3586_37bd;
        other.weight_decay = 0;
        other.learning_rates = [0x3b03_126f, 0x3a83_126f];
        // Hold all public inputs fixed. The second assignment is unsatisfied
        // because its recipe/nonce do not open the first commitment, but its
        // verifier circuit is exactly identical, not selected by secret values.
        let b = compile(&other, [0x22; 32], Some(a.recipe_commitment));
        assert_eq!(a.circuit.program, b.circuit.program);
        assert!(b.circuit.check().is_err());
        let valid_b = compile(&other, [0x22; 32], None);
        valid_b.circuit.check().unwrap();
    }
    #[test]
    fn private_recipe_domain_is_constrained_not_a_host_check() {
        for (index, raw) in [
            (0, ONE),
            (1, 0x7f80_0000),
            (2, 0),
            (3, ONE + 1),
            (4, 0x8000_0000),
            (5, 0x7fc0_0000),
            (0, 0x8000_0001),
        ] {
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let mut r = recipe();
            let mut words = r.words();
            words[index] = raw;
            r.beta1 = words[0];
            r.beta2 = words[1];
            r.epsilon = words[2];
            r.weight_decay = words[3];
            r.learning_rates = [words[4], words[5]];
            allocate_recipe(&mut b, &r);
            assert!(b.c.check().is_err(), "domain index={index} raw={raw:08x}");
        }
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let r = Recipe {
            beta1: 0,
            beta2: 0,
            epsilon: 1,
            weight_decay: ONE,
            learning_rates: [1, ONE],
        };
        allocate_recipe(&mut b, &r);
        b.c.check().unwrap();
    }
    #[test]
    fn private_recipe_commitment_and_derived_coefficients_reject_tampering() {
        let good = compile(&recipe(), [0x11; 32], None);
        for index in 0..6 {
            let mut bad = good.clone();
            let w = &bad.recipe_wires[index];
            let raw = bad.circuit.witness[w.raw].into_bigint().0[0] as u32 ^ 1;
            replace(&mut bad.circuit, w, raw);
            assert!(bad.circuit.check().is_err());
        }
        let mut nonce_bad = good.clone();
        let nw = nonce_bad.nonce_wires[17][3];
        nonce_bad.circuit.witness[nw] = B::one() - nonce_bad.circuit.witness[nw];
        assert!(nonce_bad.circuit.check().is_err());
        let mut root = good.recipe_commitment;
        root[0] ^= 1;
        let bad_root = compile(&recipe(), [0x11; 32], Some(root));
        assert!(bad_root.circuit.check().is_err());
        for step in 0..2 {
            for w in [
                &good.coefficients[step].beta1_power,
                &good.coefficients[step].beta2_power,
                &good.coefficients[step].bc1,
                &good.coefficients[step].bc2,
                &good.coefficients[step].bias_sqrt,
                &good.coefficients[step].negative_step_size,
                &good.coefficients[step].decay_multiplier,
            ] {
                let mut bad = good.circuit.clone();
                let raw = bad.witness[w.raw].into_bigint().0[0] as u32 ^ 1;
                replace(&mut bad, w, raw);
                assert!(bad.check().is_err());
            }
        }
    }
    #[test]
    fn private_recipe_step2_uses_actual_prior_moments_and_weights() {
        let good = compile(&recipe(), [0x11; 32], None);
        let first = good.circuit.outputs[..3].to_vec();
        for w in first {
            let mut bad = good.circuit.clone();
            replace(&mut bad, &w, 0);
            assert!(bad.check().is_err());
        }
        let mut bad = good.circuit.clone();
        replace(&mut bad, &good.circuit.outputs[3], 0x3f80_0000);
        assert!(bad.check().is_err());
    }
}
