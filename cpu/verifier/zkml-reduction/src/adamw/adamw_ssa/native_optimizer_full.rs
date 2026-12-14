//! Batched two-update AdamW arithmetic for the eleven-tensor CPU development model.
//!
//! A single private_recipe proof authenticates all six settings and their exact
//! derived coefficient words. Batch programs consume those SAME authenticated
//! words through packed native commitments. They contain neither another SHA
//! opening nor host-trusted coefficients. Global distributor/assembler joins are
//! mandatory; a standalone batch does not authenticate its recipe or provenance.
use super::learning_rate_policy::LearningRatePolicy;
use super::native_optimizer_raw::NATIVE_OPTIMIZER_BOUNDARY_ROLES;
use super::private_recipe::{self, LogicalTensorChunk, PrivateRecipeCircuit, Recipe};
use super::private_updated_shadow::{
    append_updated_fp8_builder, append_updated_gain_builder, updated_fp8_shadow, updated_gain_proxy,
};
use super::{AdamwInput, Builder, Circuit, CircuitError, RangeMode, Wire, WordWires};
use ark_ff::PrimeField;

pub const VERSION: &[u8] = b"FULL-CPU-ADAMW-RAW-FP32-116-PRIVATE-RECIPE-STATE-v1\0";
/// New floating forward handoffs use raw FP32 boundaries exclusively. The last
/// three auxiliary groups retain raw W0/W1/W2, without field-format casts.
pub const RAW_FLOAT_VERSION: &[u8] = b"FULL-CPU-ADAMW-116-RAW-FLOAT-BOUNDARIES-v1\0";
pub const PARAMETERS: usize = 116;
pub const STATE_WORDS: usize = 22;
pub const BATCH_WIDTH: usize = 8;
pub const TENSOR_NAMES: [&str; 11] = [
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
pub const TENSOR_LENGTHS: [usize; 11] = [16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4];
/// Packed batch vector starts with state22 then each of the twelve existing
/// raw_optimizer endpoint groups in its canonical role order.
pub const BATCH_GROUPS: usize = 12;
pub const OUTPUT_GROUPS: usize = 9;
pub const OUTPUT_TO_BATCH: [usize; OUTPUT_GROUPS] = [0, 1, 2, 3, 7, 8, 11, 9, 10];
pub const OUTPUT_NAMES: [&str; OUTPUT_GROUPS] = [
    "raw-m1", "raw-v1", "raw-m2", "raw-v2", "raw-w1", "raw-w2", "proxy-w0", "proxy-w1", "proxy-w2",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policy {
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
}
impl Policy {
    pub fn context(&self, stage: &[u8]) -> Vec<u8> {
        let mut out = VERSION.to_vec();
        out.extend(self.run);
        out.extend(self.profile);
        out.extend(self.recipe_commitment);
        out.extend(self.lr_policy.canonical_bytes());
        out.extend((stage.len() as u64).to_le_bytes());
        out.extend(stage);
        out
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSpec {
    pub index: usize,
    pub role: usize,
    pub tensor_offset: usize,
    pub global_offset: usize,
    pub len: usize,
}
impl BatchSpec {
    pub fn validate(&self) -> Result<(), CircuitError> {
        if batches().get(self.index) != Some(self) {
            return Err(CircuitError::Shape);
        }
        Ok(())
    }
    pub fn packed_len(&self) -> usize {
        STATE_WORDS + BATCH_GROUPS * self.len
    }
    pub fn packed_index(&self, role: usize, local: usize) -> Result<usize, CircuitError> {
        self.validate()?;
        if role >= BATCH_GROUPS || local >= self.len {
            return Err(CircuitError::Shape);
        }
        Ok(STATE_WORDS + role * self.len + local)
    }
    pub fn chunk(&self) -> LogicalTensorChunk {
        LogicalTensorChunk {
            logical_tensor_len: TENSOR_LENGTHS[self.role],
            global_offset: self.tensor_offset,
        }
    }
}
pub fn batches() -> Vec<BatchSpec> {
    let mut out = Vec::new();
    let mut global = 0;
    for (role, &len) in TENSOR_LENGTHS.iter().enumerate() {
        for offset in (0..len).step_by(BATCH_WIDTH) {
            out.push(BatchSpec {
                index: out.len(),
                role,
                tensor_offset: offset,
                global_offset: global + offset,
                len: (len - offset).min(BATCH_WIDTH),
            });
        }
        global += len;
    }
    out
}
#[derive(Clone, Debug)]
pub struct FullInput {
    pub raw_weights: Vec<u32>,
    pub gradients: [Vec<u32>; 2],
}
impl FullInput {
    pub fn validate(&self) -> Result<(), CircuitError> {
        if self.raw_weights.len() != PARAMETERS
            || self.gradients.iter().any(|g| g.len() != PARAMETERS)
        {
            return Err(CircuitError::Shape);
        }
        Ok(())
    }
    pub fn batch(&self, spec: BatchSpec) -> Result<AdamwInput, CircuitError> {
        self.validate()?;
        spec.validate()?;
        let range = spec.global_offset..spec.global_offset + spec.len;
        Ok(AdamwInput {
            weights: self.raw_weights[range.clone()].to_vec(),
            gradients: self.gradients.each_ref().map(|g| g[range.clone()].to_vec()),
        })
    }
}
pub struct StateCircuit {
    pub compiled: PrivateRecipeCircuit,
    pub words: Vec<WordWires>,
}
impl StateCircuit {
    pub fn values(&self) -> Vec<u32> {
        self.words
            .iter()
            .map(|w| self.compiled.circuit.witness[w.raw].into_bigint().0[0] as u32)
            .collect()
    }
    pub fn groups(&self) -> Vec<(String, Vec<Wire>)> {
        vec![(
            "private-recipe-coefficient-state".into(),
            self.words.iter().map(|w| w.raw).collect(),
        )]
    }
}
/// Reuse the COMPLETE established private_recipe equations, including SHA and
/// derived coefficients. The valid zero-valued dummy update is unclaimed; its
/// retained gates are prototype overhead, not an actual model-coordinate proof.
pub fn compile_state(
    recipe: &Recipe,
    nonce: [u8; 32],
    policy: &Policy,
) -> Result<StateCircuit, CircuitError> {
    let compiled = private_recipe::compile_private_recipe_chunk_with_mode(
        &AdamwInput {
            weights: vec![0],
            gradients: [vec![0], vec![0]],
        },
        recipe,
        nonce,
        policy.run,
        policy.profile,
        policy.recipe_commitment,
        LogicalTensorChunk::full(1),
        RangeMode::ByteLookupGkr,
        &policy.lr_policy,
    )?;
    let mut words = compiled.recipe_wires.to_vec();
    words.extend([compiled.omb1.clone(), compiled.omb2.clone()]);
    for c in &compiled.coefficients {
        words.extend([
            c.beta1_power.clone(),
            c.beta2_power.clone(),
            c.bc1.clone(),
            c.bc2.clone(),
            c.bias_sqrt.clone(),
            c.negative_step_size.clone(),
            c.decay_multiplier.clone(),
        ]);
    }
    if words.len() != STATE_WORDS {
        return Err(CircuitError::Shape);
    }
    Ok(StateCircuit { compiled, words })
}
pub fn dummy_recipe(policy: &Policy) -> Recipe {
    let bounds = policy.lr_policy.bounds();
    Recipe {
        beta1: 0.5f32.to_bits(),
        beta2: 0.75f32.to_bits(),
        epsilon: 2f32.powi(-10).to_bits(),
        weight_decay: 0,
        learning_rates: [bounds[0][0], bounds[1][0]],
    }
}
pub fn template_state(policy: &Policy) -> Result<StateCircuit, CircuitError> {
    compile_state(&dummy_recipe(policy), [0; 32], policy)
}

pub struct BatchCircuit {
    pub circuit: Circuit,
    pub state: Vec<WordWires>,
    pub groups: Vec<Vec<Wire>>,
    pub packed: Vec<Wire>,
    pub spec: BatchSpec,
}
impl BatchCircuit {
    pub fn packed_values(&self) -> Vec<crate::goldilocks::Goldilocks> {
        self.packed
            .iter()
            .map(|&w| self.circuit.witness[w])
            .collect()
    }
    pub fn argument_groups(&self) -> Vec<(String, Vec<Wire>)> {
        vec![(
            format!("optimizer-batch-{:02}", self.spec.index),
            self.packed.clone(),
        )]
    }
}
/// All primitive FP32 operations match private_recipe, including fused first
/// moments and the per-LOGICAL-tensor second-moment prefix/tail distinction.
/// Recipe/coefficients are private input WORDS and must be authenticated by the
/// global distributor, rather than treated as public constants or host hints.
pub fn compile_batch(
    spec: BatchSpec,
    state: &[u32],
    input: &AdamwInput,
) -> Result<BatchCircuit, CircuitError> {
    compile_batch_mode(spec, state, input, false)
}
pub fn compile_batch_raw_float(
    spec: BatchSpec,
    state: &[u32],
    input: &AdamwInput,
) -> Result<BatchCircuit, CircuitError> {
    compile_batch_mode(spec, state, input, true)
}
fn compile_batch_mode(
    spec: BatchSpec,
    state: &[u32],
    input: &AdamwInput,
    raw_float: bool,
) -> Result<BatchCircuit, CircuitError> {
    spec.validate()?;
    if state.len() != STATE_WORDS
        || input.weights.len() != spec.len
        || input.gradients.iter().any(|g| g.len() != spec.len)
    {
        return Err(CircuitError::Shape);
    }
    let n = spec.len;
    let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
    let state = state.iter().map(|&v| b.word(v)).collect::<Vec<_>>();
    let mut w = input.weights.iter().map(|&v| b.word(v)).collect::<Vec<_>>();
    let gs = input
        .gradients
        .iter()
        .map(|g| g.iter().map(|&v| b.word(v)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    b.c.inputs.extend(state.iter().cloned());
    b.c.inputs.extend(w.iter().cloned());
    for g in &gs {
        b.c.inputs.extend(g.iter().cloned());
    }
    let w0 = w.clone();
    let zero = b.const_word(0);
    let mut m = vec![zero.clone(); n];
    let mut v = vec![zero; n];
    let mut masters = vec![w0.clone()];
    let mut moments = Vec::new();
    for step in 0..2 {
        let c = 8 + 7 * step;
        let bias = &state[c + 4];
        let negstep = &state[c + 5];
        let decay = &state[c + 6];
        let mut wn = Vec::new();
        let mut mn = Vec::new();
        let mut vn = Vec::new();
        for i in 0..n {
            let g = &gs[step][i];
            let wd = b.op(super::Op::Mul, &w[i], Some(decay), None)?;
            let difference = b.op(super::Op::Sub, g, Some(&m[i]), None)?;
            let mi = b.op(super::Op::Fma, &state[6], Some(&difference), Some(&m[i]))?;
            let vd = b.op(super::Op::Mul, &v[i], Some(&state[1]), None)?;
            let sg = b.op(super::Op::Mul, &state[7], Some(g), None)?;
            let vi = if spec.chunk().uses_separate_second_moment(i)? {
                let product = b.op(super::Op::Mul, &sg, Some(g), None)?;
                b.op(super::Op::Add, &vd, Some(&product), None)?
            } else {
                b.op(super::Op::Fma, &sg, Some(g), Some(&vd))?
            };
            let root = b.op(super::Op::Sqrt, &vi, None, None)?;
            let corrected = b.op(super::Op::Div, &root, Some(bias), None)?;
            let denominator = b.op(super::Op::Add, &corrected, Some(&state[2]), None)?;
            let scaled = b.op(super::Op::Mul, negstep, Some(&mi), None)?;
            let delta = b.op(super::Op::Div, &scaled, Some(&denominator), None)?;
            wn.push(b.op(super::Op::Add, &wd, Some(&delta), None)?);
            mn.push(mi);
            vn.push(vi);
        }
        b.c.outputs.extend(wn.iter().cloned());
        b.c.outputs.extend(mn.iter().cloned());
        b.c.outputs.extend(vn.iter().cloned());
        masters.push(wn.clone());
        moments.push((mn.clone(), vn.clone()));
        w = wn;
        m = mn;
        v = vn;
    }
    let mut proxies = Vec::new();
    for words in &masters {
        if raw_float {
            proxies.push(words.iter().map(|word| word.raw).collect());
            continue;
        }
        let mut fields = Vec::new();
        for word in words {
            let raw = b.value(word.raw) as u32;
            let proxy = if spec.role < 8 {
                let q = updated_fp8_shadow(raw)?;
                append_updated_fp8_builder(&mut b, word, q.code, q.field_word)?
            } else {
                append_updated_gain_builder(&mut b, word, updated_gain_proxy(raw)?)?
            };
            fields.push(proxy.proxy_field);
        }
        proxies.push(fields);
    }
    let raw = |words: &[WordWires]| words.iter().map(|w| w.raw).collect::<Vec<_>>();
    let groups = vec![
        raw(&moments[0].0),
        raw(&moments[0].1),
        raw(&moments[1].0),
        raw(&moments[1].1),
        raw(&masters[0]),
        raw(&gs[0]),
        raw(&gs[1]),
        raw(&masters[1]),
        raw(&masters[2]),
        proxies[1].clone(),
        proxies[2].clone(),
        proxies[0].clone(),
    ];
    if groups.len() != BATCH_GROUPS || NATIVE_OPTIMIZER_BOUNDARY_ROLES.len() != BATCH_GROUPS + 1 {
        return Err(CircuitError::Shape);
    }
    let mut packed = state.iter().map(|w| w.raw).collect::<Vec<_>>();
    for group in &groups {
        packed.extend(group);
    }
    Ok(BatchCircuit {
        circuit: b.c,
        state,
        groups,
        packed,
        spec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::One;
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0.5f32.to_bits(),
            beta2: 0.75f32.to_bits(),
            epsilon: 2f32.powi(-10).to_bits(),
            weight_decay: 0.01f32.to_bits(),
            learning_rates: [2f32.powi(-10).to_bits(); 2],
        }
    }
    fn policy() -> Policy {
        let recipe = recipe();
        let run = [1; 32];
        let profile = [2; 32];
        Policy {
            run,
            profile,
            recipe_commitment: private_recipe::recipe_commitment(&recipe, [3; 32], run, profile),
            lr_policy: LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap(),
        }
    }
    #[test]
    fn full_optimizer_canonical_layout_covers_all_unique_parameters_exactly_once() {
        let plan = batches();
        assert_eq!(plan.len(), 16);
        let mut seen = vec![false; PARAMETERS];
        for s in plan {
            s.validate().unwrap();
            assert!(s.len <= 8);
            for i in s.global_offset..s.global_offset + s.len {
                assert!(!seen[i]);
                seen[i] = true;
            }
            assert_eq!(s.packed_len(), STATE_WORDS + 12 * s.len);
            assert_eq!(s.chunk().logical_tensor_len, TENSOR_LENGTHS[s.role]);
        }
        assert!(seen.into_iter().all(|x| x));
        let mut bad = batches()[0];
        bad.global_offset = 1;
        assert!(bad.validate().is_err());
    }
    #[test]
    fn recipe_state_exports_exact_original_words_and_coefficients_not_host_copies() {
        let state = compile_state(&recipe(), [3; 32], &policy()).unwrap();
        state.compiled.circuit.check().unwrap();
        assert_eq!(state.values()[..6], recipe().words());
        assert_eq!(state.words[6], state.compiled.omb1);
        assert_eq!(state.words[7], state.compiled.omb2);
        assert_eq!(state.words[12], state.compiled.coefficients[0].bias_sqrt);
        assert_eq!(
            state.words[20],
            state.compiled.coefficients[1].negative_step_size
        );
        for word in &state.words {
            let mut bad = state.compiled.circuit.clone();
            bad.witness[word.raw] += crate::goldilocks::Goldilocks::one();
            assert!(bad.check().is_err());
        }
    }
    #[test]
    fn batches_preserve_private_recipe_raw_outputs_in_matrix_prefix_and_gain_tail() {
        let state = compile_state(&recipe(), [3; 32], &policy()).unwrap();
        let values = state.values();
        for spec in [batches()[0], batches()[1], batches()[10], batches()[15]] {
            let input = AdamwInput {
                weights: vec![1.25f32.to_bits(); spec.len],
                gradients: [
                    vec![1.0e-8f32.to_bits(); spec.len],
                    vec![(-0.125f32).to_bits(); spec.len],
                ],
            };
            let c = compile_batch(spec, &values, &input).unwrap();
            c.circuit.check().unwrap();
            let expected = private_recipe::native_recipe_oracle(&input, &recipe(), spec.chunk());
            let actual = c
                .circuit
                .outputs
                .iter()
                .map(|w| c.circuit.witness[w.raw].into_bigint().0[0] as u32)
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            for group in &c.groups {
                let mut bad = c.circuit.clone();
                bad.witness[group[0]] += crate::goldilocks::Goldilocks::one();
                assert!(bad.check().is_err());
            }
            eprintln!(
                "FULL_ADAMW_BATCH_SHAPE index={} len={} wires={} linear={} mul={} bytequeries={}",
                spec.index,
                spec.len,
                c.circuit.program.wires,
                c.circuit.program.linear.len(),
                c.circuit.program.mul.len(),
                c.circuit.program.byte_queries.len()
            );
        }
    }
    #[test]
    fn raw_float_boundaries_keep_small_masters_and_remove_irrelevant_gain_proxy_limits() {
        let state = compile_state(&recipe(), [3; 32], &policy()).unwrap();
        let spec = *batches().last().unwrap();
        let input = AdamwInput {
            weights: vec![
                1,
                0x8000_0001,
                8192.125f32.to_bits(),
                (1f32 + 2f32.powi(-23)).to_bits(),
            ],
            gradients: [vec![0; spec.len], vec![0; spec.len]],
        };
        // The historical gain execution proxy deliberately admits only |x|<2048.
        // Raw-only optimizer arithmetic must not inherit that unrelated bound.
        assert!(compile_batch(spec, &state.values(), &input).is_err());
        let c = compile_batch_raw_float(spec, &state.values(), &input).unwrap();
        c.circuit.check().unwrap();
        let actual = c
            .circuit
            .outputs
            .iter()
            .map(|w| c.circuit.witness[w.raw].into_bigint().0[0] as u32)
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            private_recipe::native_recipe_oracle(&input, &recipe(), spec.chunk())
        );
        for i in 0..spec.len {
            assert_eq!(
                c.circuit.witness[c.groups[11][i]],
                crate::goldilocks::Goldilocks::from(input.weights[i])
            );
            assert_eq!(c.groups[9][i], c.groups[7][i]);
            assert_eq!(c.groups[10][i], c.groups[8][i]);
        }
        let dummy = AdamwInput {
            weights: vec![0; spec.len],
            gradients: [vec![0; spec.len], vec![0; spec.len]],
        };
        let old = compile_batch(spec, &state.values(), &dummy).unwrap();
        let new = compile_batch_raw_float(spec, &state.values(), &dummy).unwrap();
        assert_ne!(old.circuit.program.digest(), new.circuit.program.digest());
    }
}
