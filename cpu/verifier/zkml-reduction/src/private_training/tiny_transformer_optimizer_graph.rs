//! Native tiny-transformer full-tree clipping and fixed fresh/second AdamW steps.
//!
//! The reduction and fusion order below is recovered from the frozen optimized
//! HLO and the corresponding arm64 CPU objects, not the older 512-weight
//! optimizer. All 792 gradient inputs are finite raw binary32 words: there is
//! deliberately no BF16 grid assertion. The fresh recipe constrains moments and
//! counters to positive zero. The carried-second recipe consumes arbitrary
//! incoming moments and constrains all three raw counters to one, then two.
//! Its caller must bind those incoming moments to the preceding step state.
//!
//! The graph is verifier-owned and contains real exact FP32/FTZ operation
//! constraints when compiled. Its execution and fixture comparisons alone are
//! not a proof of the transformer, nor do they authenticate graph endpoints.

use super::fp32_graph::{Error, Graph, NodeId, Op};
use super::tiny_transformer::parameters;
use std::collections::HashMap;

pub const COORDINATES: usize = 792;
pub const LEAVES: usize = 12;
pub const INPUT_WORDS: usize = 4 * COORDINATES + 4;
pub const OUTPUT_WORDS: usize = 5 * COORDINATES + 5;
pub const LEAF_WORDS: [usize; LEAVES] = [64, 64, 64, 64, 128, 128, 128, 8, 8, 8, 64, 64];
pub const LEAF_OFFSETS: [usize; LEAVES] = [0, 64, 128, 192, 256, 384, 512, 640, 648, 656, 664, 728];
/// Native final instructions add the embedding reduction (s1) before the head
/// reduction (s2). Tracing their original buffer loads, and a direct native
/// object regression, disambiguates those similar SIMD reduction loops.
pub const NORM_LEAF_ORDER: [usize; LEAVES] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
pub const LEARNING_RATE_BITS: u32 = 0x3a1d_4952;
pub const NEGATIVE_LEARNING_RATE_BITS: u32 = 0xba1d_4952;
const ONE: u32 = 0x3f80_0000;
const BETA1: u32 = 0x3f66_6666;
const BETA2: u32 = 0x3f73_3333;
const MOMENT1: u32 = 0x3dcc_cccd;
const MOMENT2: u32 = 0x3d4c_cccd;
const EPSILON: u32 = 0x322b_cc77;

// Recovered from the pinned arm64 CPU power(beta, f32(count)) at Adam count
// two. The second-step graph constrains FP32 multiplication to these native
// words, and binds that fixed-count case to the incoming raw Adam counter.
const SECOND_BETA1_POWER: u32 = 0x3f4f_5c28;
const SECOND_BETA2_POWER: u32 = 0x3f67_0a3d;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Fresh,
    CarriedSecond,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub weights: Vec<NodeId>,
    pub gradients: Vec<NodeId>,
    pub m0: Vec<NodeId>,
    pub v0: Vec<NodeId>,
    /// Raw s32 words, in the public tiny-transformer counter order.
    pub counters: [NodeId; 3],
    pub learning_rate: NodeId,
}

impl Inputs {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.weights
            .iter()
            .chain(&self.gradients)
            .chain(&self.m0)
            .chain(&self.v0)
            .copied()
            .chain(self.counters)
            .chain([self.learning_rate])
            .collect()
    }

    fn validate(&self, graph: &Graph) -> Result<(), Error> {
        if [&self.weights, &self.gradients, &self.m0, &self.v0]
            .iter()
            .any(|words| words.len() != COORDINATES)
            || self.ordered().iter().any(|&id| id >= graph.nodes.len())
        {
            return Err(Error::Graph("tiny optimizer input shape or node"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub clipped: Vec<NodeId>,
    pub m1: Vec<NodeId>,
    pub v1: Vec<NodeId>,
    pub update: Vec<NodeId>,
    pub weights1: Vec<NodeId>,
    pub norm: NodeId,
    pub counters: [NodeId; 3],
    pub learning_rate: NodeId,
    /// Native leaf reductions, in the approved twelve-parameter order.
    /// These are witness nodes, not extra historical native return values.
    pub leaf_sums: [NodeId; LEAVES],
}

impl Outputs {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.clipped
            .iter()
            .chain(&self.m1)
            .chain(&self.v1)
            .chain(&self.update)
            .chain(&self.weights1)
            .copied()
            .chain([self.norm])
            .chain(self.counters)
            .chain([self.learning_rate])
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub graph: Graph,
    pub inputs: Inputs,
    pub outputs: Outputs,
}

/// Typed raw-word inputs. This convenience adapter does not assert inputs;
/// the graph's stage-specific constraints do that work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Values {
    pub weights: Vec<u32>,
    pub gradients: Vec<u32>,
    pub m0: Vec<u32>,
    pub v0: Vec<u32>,
    pub counters: [u32; 3],
    pub learning_rate: u32,
}

impl Values {
    pub fn ordered(&self) -> Result<Vec<u32>, Error> {
        if [&self.weights, &self.gradients, &self.m0, &self.v0]
            .iter()
            .any(|words| words.len() != COORDINATES)
        {
            return Err(Error::Graph("tiny optimizer value shape"));
        }
        Ok(self
            .weights
            .iter()
            .chain(&self.gradients)
            .chain(&self.m0)
            .chain(&self.v0)
            .copied()
            .chain(self.counters)
            .chain([self.learning_rate])
            .collect())
    }
}

struct Native<'a> {
    graph: &'a mut Graph,
    cleaned: HashMap<NodeId, NodeId>,
}

impl Native<'_> {
    fn flush(&mut self, word: NodeId) -> NodeId {
        if let Some(&id) = self.cleaned.get(&word) {
            return id;
        }
        let id = self.graph.flush(word);
        self.cleaned.insert(word, id);
        self.cleaned.insert(id, id);
        id
    }

    fn op(&mut self, op: Op, a: NodeId, b: Option<NodeId>, c: Option<NodeId>) -> NodeId {
        let a = self.flush(a);
        let b = b.map(|id| self.flush(id));
        let c = c.map(|id| self.flush(id));
        let id = self.graph.operation_simplified(op, a, b, c);
        self.flush(id)
    }

    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Add, a, Some(b), None)
    }
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Sub, a, Some(b), None)
    }
    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Mul, a, Some(b), None)
    }
    fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Div, a, Some(b), None)
    }
    fn sqrt(&mut self, a: NodeId) -> NodeId {
        self.op(Op::Sqrt, a, None, None)
    }
    fn fma(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.op(Op::Fma, a, Some(b), Some(c))
    }

    fn leaf_norm(&mut self, gradients: &[NodeId], columns: usize, zero: NodeId) -> NodeId {
        if gradients.len() == 8 {
            // add_sqrt_fusion native offsets 0x3d0..0x3ec (FP32 gain),
            // 0x408..0x46c and 0x488..0x4ec (BF16 gains expanded to FP32).
            let mut sum = self.mul(gradients[1], gradients[1]);
            sum = self.fma(gradients[0], gradients[0], sum);
            for &g in &gradients[2..] {
                sum = self.fma(g, g, sum);
            }
            return sum;
        }
        // The native SIMD kernel holds four row accumulators. It visits all
        // columns in a row group before the next four-row group. Each square
        // accumulation is one FMA, including the first accumulation into +0.
        // The returned LM-head gradient is transposed relative to its native
        // source buffer; mapping to canonical row coordinates gives this same
        // order. The embedding's native shuffle sequence gives it too.
        let mut lanes = [zero; 4];
        for block in 0..gradients.len() / (4 * columns) {
            for column in 0..columns {
                for lane in 0..4 {
                    let g = gradients[(block * 4 + lane) * columns + column];
                    lanes[lane] = self.fma(g, g, lanes[lane]);
                }
            }
        }
        let low = self.add(lanes[0], lanes[1]);
        let high = self.add(lanes[2], lanes[3]);
        self.add(low, high)
    }
}

/// Append the fixed fresh native operation recipe to an approved graph.
/// Caller-owned endpoints can thus be joined directly to a full-model graph.
pub fn append(graph: &mut Graph, inputs: &Inputs) -> Result<Outputs, Error> {
    append_stage(graph, inputs, Stage::Fresh)
}

/// Append the fixed native second step, with incoming raw counters all one.
/// Incoming moments are consumed without fresh-zero assertions. The enclosing
/// model/statement must bind them to the preceding optimizer state's outputs.
/// This recipe authorizes exactly the second step, not arbitrary later counts.
pub fn append_carried_second(graph: &mut Graph, inputs: &Inputs) -> Result<Outputs, Error> {
    append_stage(graph, inputs, Stage::CarriedSecond)
}

fn append_stage(graph: &mut Graph, inputs: &Inputs, stage: Stage) -> Result<Outputs, Error> {
    inputs.validate(graph)?;
    let parameters = parameters();
    if parameters.len() != LEAVES
        || parameters
            .iter()
            .enumerate()
            .any(|(i, p)| p.offset != LEAF_OFFSETS[i] || p.words != LEAF_WORDS[i])
        || parameters
            .iter()
            .filter(|p| p.weight_decay)
            .map(|p| p.words)
            .sum::<usize>()
            != 704
    {
        return Err(Error::Graph("tiny optimizer public parameter layout"));
    }

    let zero = graph.constant(0);
    let one = graph.constant(ONE);
    // Preserve the historical fresh recipe's constant/node insertion order.
    // These are raw s32 words, not FP32 encodings of one or two.
    let next_counter = graph.constant(match stage {
        Stage::Fresh => 1,
        Stage::CarriedSecond => 2,
    });
    let lr = graph.constant(LEARNING_RATE_BITS);
    let negative_lr_literal = graph.constant(NEGATIVE_LEARNING_RATE_BITS);
    let beta1 = graph.constant(BETA1);
    let beta2 = graph.constant(BETA2);
    let moment1 = graph.constant(MOMENT1);
    let moment2 = graph.constant(MOMENT2);
    let epsilon = graph.constant(EPSILON);
    let (m0, v0): (Vec<_>, Vec<_>) = match stage {
        Stage::Fresh => (
            inputs
                .m0
                .iter()
                .map(|&id| graph.assert_equal(id, zero))
                .collect(),
            inputs
                .v0
                .iter()
                .map(|&id| graph.assert_equal(id, zero))
                .collect(),
        ),
        Stage::CarriedSecond => (inputs.m0.clone(), inputs.v0.clone()),
    };
    // Keep the raw integer transition and stage assertions in output ancestry,
    // including when the caller extracts an optimizer subgraph. The Adam
    // counter additionally remains an ancestor of both bias corrections.
    let prior_counter = match stage {
        Stage::Fresh => zero,
        Stage::CarriedSecond => graph.constant(1),
    };
    let mut counters = [next_counter; 3];
    let mut checked_counter = [zero; 3];
    for i in 0..3 {
        let checked = graph.assert_equal(inputs.counters[i], prior_counter);
        checked_counter[i] = graph.eq_bits(checked, prior_counter);
        counters[i] = graph.select(checked_counter[i], next_counter, zero);
    }
    let checked_lr = graph.assert_equal(inputs.learning_rate, lr);
    let valid_lr = graph.eq_bits(checked_lr, lr);
    let negative_lr = graph.select(valid_lr, negative_lr_literal, zero);
    let mut n = Native {
        graph,
        cleaned: HashMap::new(),
    };
    let (power1, power2) = match stage {
        Stage::Fresh => (beta1, beta2),
        Stage::CarriedSecond => {
            // This is a specialized count-two native power case, not a
            // general replacement of the native power operation by Mul.
            // Prove the exact squares and pin their raw words to the captured
            // native results before attaching the checked Adam count below.
            let square1 = n.mul(beta1, beta1);
            let native1 = n.graph.constant(SECOND_BETA1_POWER);
            let power1 = n.graph.assert_equal(square1, native1);
            let square2 = n.mul(beta2, beta2);
            let native2 = n.graph.constant(SECOND_BETA2_POWER);
            let power2 = n.graph.assert_equal(square2, native2);
            (power1, power2)
        }
    };
    let bias_beta1 = n.graph.select(checked_counter[2], power1, zero);
    let bias_beta2 = n.graph.select(checked_counter[2], power2, zero);

    let mut leaf_sums = [zero; LEAVES];
    for leaf in 0..LEAVES {
        let start = LEAF_OFFSETS[leaf];
        let columns = if leaf == 6 { 16 } else { 8 };
        leaf_sums[leaf] = n.leaf_norm(
            &inputs.gradients[start..start + LEAF_WORDS[leaf]],
            columns,
            zero,
        );
    }
    let mut sum = leaf_sums[NORM_LEAF_ORDER[0]];
    for &leaf in &NORM_LEAF_ORDER[1..] {
        sum = n.add(sum, leaf_sums[leaf]);
    }
    let norm = n.sqrt(sum);
    let less_one = n.graph.less(norm, one);
    // The native selected expression is norm<1 ? g : g/norm. Its inactive
    // division can be NaN at norm=0. A safe inactive denominator keeps this
    // finite graph total on zero gradients without changing any selected word.
    let denominator = n.graph.select(less_one, one, norm);

    // The stage fixes the native power at count one or two. Preserve the
    // HLO/native division and multiply order for either bias correction.
    let correction1 = n.sub(one, bias_beta1);
    let correction2 = n.sub(one, bias_beta2);
    let mut out = Outputs {
        clipped: Vec::with_capacity(COORDINATES),
        m1: Vec::with_capacity(COORDINATES),
        v1: Vec::with_capacity(COORDINATES),
        update: Vec::with_capacity(COORDINATES),
        weights1: Vec::with_capacity(COORDINATES),
        norm,
        counters,
        learning_rate: checked_lr,
        leaf_sums,
    };
    for parameter in parameters {
        for i in parameter.offset..parameter.offset + parameter.words {
            let divided = n.div(inputs.gradients[i], denominator);
            let q = n.graph.select(less_one, inputs.gradients[i], divided);
            // The native FP32-gradient final-gain (.8) and embedding (.5)
            // kernels round the prior-moment product, then fuse the scaled
            // gradient into it. Other kernels round gradient scaling first.
            // Fresh +0 moments made those orders equivalent; preserve that
            // historical graph exactly.
            let prior_m_first =
                parameter.offset == LEAF_OFFSETS[9] || parameter.offset == LEAF_OFFSETS[10];
            let m1 = if stage == Stage::CarriedSecond && prior_m_first {
                let prior_m = n.mul(beta1, m0[i]);
                n.fma(moment1, q, prior_m)
            } else {
                let scaled_m = n.mul(moment1, q);
                n.fma(beta1, m0[i], scaled_m)
            };
            let square = n.mul(q, q);
            let scaled_v = n.mul(moment2, square);
            let v1 = n.fma(beta2, v0[i], scaled_v);
            let corrected_v = n.div(v1, correction2);
            let root = n.sqrt(corrected_v);
            let stabilized = n.add(root, epsilon);
            let ratio_denominator = n.mul(correction1, stabilized);
            let ratio = n.div(m1, ratio_denominator);
            let direction = if parameter.weight_decay {
                n.fma(moment1, inputs.weights[i], ratio)
            } else {
                ratio
            };
            let update = n.mul(negative_lr, direction);
            // The native master kernel fuses independently of the separately
            // returned, rounded update. It is not Add(w, returned_update).
            let weights1 = n.fma(negative_lr, direction, inputs.weights[i]);
            out.clipped.push(q);
            out.m1.push(m1);
            out.v1.push(v1);
            out.update.push(update);
            out.weights1.push(weights1);
        }
    }
    Ok(out)
}

pub fn recipe() -> Result<Recipe, Error> {
    recipe_stage(Stage::Fresh)
}

pub fn carried_second_recipe() -> Result<Recipe, Error> {
    recipe_stage(Stage::CarriedSecond)
}

fn recipe_stage(stage: Stage) -> Result<Recipe, Error> {
    let mut graph = Graph::new(INPUT_WORDS);
    let inputs = Inputs {
        weights: (0..COORDINATES).collect(),
        gradients: (COORDINATES..2 * COORDINATES).collect(),
        m0: (2 * COORDINATES..3 * COORDINATES).collect(),
        v0: (3 * COORDINATES..4 * COORDINATES).collect(),
        counters: [4 * COORDINATES, 4 * COORDINATES + 1, 4 * COORDINATES + 2],
        learning_rate: 4 * COORDINATES + 3,
    };
    let outputs = append_stage(&mut graph, &inputs, stage)?;
    graph.outputs = outputs.ordered();
    graph.validate()?;
    Ok(Recipe {
        graph,
        inputs,
        outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::super::fp32_graph::Node;
    use super::*;

    fn carried_values() -> Values {
        Values {
            weights: vec![0; COORDINATES],
            gradients: vec![0; COORDINATES],
            m0: vec![0; COORDINATES],
            v0: vec![0; COORDINATES],
            counters: [1; 3],
            learning_rate: LEARNING_RATE_BITS,
        }
    }

    #[test]
    fn fresh_optimizer_recipe_digest_is_unchanged_and_carried_is_distinct() {
        let fresh = recipe().unwrap();
        // Independently recorded from the frozen pre-carry optimizer source.
        let digest = fresh
            .graph
            .digest()
            .unwrap()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            digest,
            "929d02637cf2eac8572de97fc96118271584d1fdf1a47a0604f08445fa6fa1f1"
        );
        let carried = carried_second_recipe().unwrap();
        assert_ne!(
            fresh.graph.digest().unwrap(),
            carried.graph.digest().unwrap()
        );
        assert_eq!(carried.graph.input_len, INPUT_WORDS);
        assert_eq!(carried.graph.outputs.len(), OUTPUT_WORDS);
    }

    #[test]
    fn carried_second_consumes_both_nonzero_moments_without_a_fresh_zero_guard() {
        let recipe = carried_second_recipe().unwrap();
        let mut input = carried_values();
        input.m0[0] = ONE;
        input.v0[0] = ONE;
        // Carried raw FP32 state is not restricted to a BF16 grid.
        input.m0[COORDINATES - 1] = 0x3e80_0001;
        input.v0[COORDINATES - 1] = 0x3e80_0003;
        let evaluated = recipe.graph.eval(&input.ordered().unwrap()).unwrap();
        assert_eq!(evaluated[recipe.outputs.norm], 0);
        assert_eq!(evaluated[recipe.outputs.m1[0]], BETA1);
        assert_eq!(evaluated[recipe.outputs.v1[0]], BETA2);
        assert_ne!(evaluated[recipe.outputs.update[0]], 0);
        assert_eq!(recipe.outputs.counters.map(|id| evaluated[id]), [2; 3]);
        assert_eq!(evaluated[recipe.outputs.learning_rate], LEARNING_RATE_BITS);

        let mut changed_m = input.clone();
        changed_m.m0[0] = 0;
        let without_m = recipe.graph.eval(&changed_m.ordered().unwrap()).unwrap();
        assert_eq!(without_m[recipe.outputs.m1[0]], 0);
        assert_eq!(without_m[recipe.outputs.update[0]], 0x8000_0000);
        assert_ne!(
            without_m[recipe.outputs.update[0]],
            evaluated[recipe.outputs.update[0]]
        );

        let mut changed_v = input.clone();
        changed_v.v0[0] = 0;
        let without_v = recipe.graph.eval(&changed_v.ordered().unwrap()).unwrap();
        assert_eq!(without_v[recipe.outputs.v1[0]], 0);
        assert_ne!(
            without_v[recipe.outputs.update[0]],
            evaluated[recipe.outputs.update[0]]
        );

        let fresh = super::recipe().unwrap();
        input.counters = [0; 3];
        assert!(fresh.graph.eval(&input.ordered().unwrap()).is_err());
    }

    #[test]
    fn carried_fp32_gradient_moment_fusions_round_the_prior_product() {
        let recipe = carried_second_recipe().unwrap();
        // Assembly-derived distinguishing case for scalar final gain (.8)
        // and SIMD embedding (.5). Swapping the rounded product gives
        // 0x3d81_3a92, one ULP below the recorded instruction schedule.
        for coordinate in [LEAF_OFFSETS[9], LEAF_OFFSETS[10]] {
            let mut input = carried_values();
            input.gradients[coordinate] = 0x3a83_126f;
            input.m0[coordinate] = 0x3d8f_5c29;
            input.v0[coordinate] = ONE;
            let evaluated = recipe.graph.eval(&input.ordered().unwrap()).unwrap();
            assert_eq!(evaluated[recipe.outputs.clipped[coordinate]], 0x3a83_126f);
            assert_eq!(evaluated[recipe.outputs.m1[coordinate]], 0x3d81_3a93);
        }
    }

    #[test]
    fn carried_second_counter_subgraphs_bind_each_raw_one_to_two_transition() {
        let recipe = carried_second_recipe().unwrap();
        let input = carried_values();
        let ordered = input.ordered().unwrap();
        for counter in 0..3 {
            let sub = recipe
                .graph
                .subgraph(&[recipe.outputs.counters[counter]])
                .unwrap();
            assert_eq!(sub.input_indices, vec![recipe.inputs.counters[counter]]);
            assert!(
                sub.graph
                    .nodes
                    .iter()
                    .any(|node| matches!(node, Node::AssertEqual { .. }))
            );
            let projected = sub.project_inputs(&ordered).unwrap();
            let evaluated = sub.graph.eval(&projected).unwrap();
            assert_eq!(evaluated[sub.graph.outputs[0]], 2);
            // Counters are s32 words; floating one is not the raw integer one.
            for invalid in [0, 2, ONE, 0x8000_0001] {
                let mut changed = ordered.clone();
                changed[recipe.inputs.counters[counter]] = invalid;
                let projected = sub.project_inputs(&changed).unwrap();
                assert!(
                    sub.graph.eval(&projected).is_err(),
                    "counter {counter}: {invalid:08x}"
                );
            }
        }
    }

    #[test]
    fn carried_update_ancestry_binds_adam_count_learning_rate_and_moments() {
        let recipe = carried_second_recipe().unwrap();
        let mut input = carried_values();
        input.m0[0] = ONE;
        input.v0[0] = ONE;
        let ordered = input.ordered().unwrap();
        let sub = recipe.graph.subgraph(&[recipe.outputs.update[0]]).unwrap();
        for id in [
            recipe.inputs.m0[0],
            recipe.inputs.v0[0],
            recipe.inputs.counters[2],
            recipe.inputs.learning_rate,
        ] {
            assert!(sub.input_indices.contains(&id), "missing update input {id}");
        }
        for (id, invalid) in [
            (recipe.inputs.counters[2], 0),
            (recipe.inputs.counters[2], 2),
            (recipe.inputs.learning_rate, LEARNING_RATE_BITS ^ 1),
        ] {
            let mut changed = ordered.clone();
            changed[id] = invalid;
            let projected = sub.project_inputs(&changed).unwrap();
            assert!(sub.graph.eval(&projected).is_err());
        }
    }

    #[test]
    fn carried_bias_powers_are_constrained_to_the_native_count_two_words() {
        let recipe = carried_second_recipe().unwrap();
        let input = carried_values().ordered().unwrap();
        let update = recipe.graph.subgraph(&[recipe.outputs.update[0]]).unwrap();
        for native_power in [SECOND_BETA1_POWER, SECOND_BETA2_POWER] {
            assert!(
                update
                    .graph
                    .nodes
                    .iter()
                    .any(|node| matches!(node, Node::Const { bits } if *bits == native_power))
            );
            let mut changed = recipe.graph.clone();
            let constant = changed
                .nodes
                .iter_mut()
                .find(|node| matches!(node, Node::Const { bits } if *bits == native_power))
                .unwrap();
            *constant = Node::Const {
                bits: native_power ^ 1,
            };
            assert!(
                changed.eval(&input).is_err(),
                "native power pin {native_power:08x}"
            );
        }
    }

    fn native_manifest(dir: &std::path::Path) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(dir.join("tree.json")).unwrap()).unwrap()
    }

    fn native_words(dir: &std::path::Path, manifest: &serde_json::Value, prefix: &str) -> Vec<u32> {
        let mut result = Vec::with_capacity(COORDINATES);
        for parameter in parameters() {
            let path = format!("{prefix}{}[<flat index 0>]", parameter.path);
            let leaf = manifest["leaves"]
                .as_array()
                .unwrap()
                .iter()
                .find(|leaf| leaf["path"].as_str() == Some(&path))
                .unwrap();
            assert_eq!(leaf["dtype"], "float32");
            let bytes = std::fs::read(dir.join(leaf["file"].as_str().unwrap())).unwrap();
            assert_eq!(bytes.len(), parameter.words * 4);
            result.extend(
                bytes
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap())),
            );
        }
        result
    }

    fn native_scalar(dir: &std::path::Path, manifest: &serde_json::Value, path: &str) -> u32 {
        let leaf = manifest["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|leaf| leaf["path"].as_str() == Some(path))
            .unwrap();
        let bytes = std::fs::read(dir.join(leaf["file"].as_str().unwrap())).unwrap();
        u32::from_le_bytes(bytes.try_into().unwrap())
    }

    /// Evaluates operation constraints' exact integer hints against declassified
    /// outputs of the unchanged pinned Marin/Optax/JAX CPU executable. This is
    /// an arithmetic regression and does not claim cryptographic acceptance.
    #[test]
    #[ignore = "requires TINY_TRANSFORMER_CARRIED_NATIVE_ROOT pointing to carried native artifacts"]
    fn carried_second_matches_every_native_moment_update_and_master_word() {
        let root = std::env::var_os("TINY_TRANSFORMER_CARRIED_NATIVE_ROOT").unwrap();
        let recipe = carried_second_recipe().unwrap();
        for fixture in ["ordinary", "repeated-token"] {
            let step = std::path::Path::new(&root)
                .join(fixture)
                .join("repetition-00")
                .join("step-2");
            let initial = step.join("inputs");
            let output = step.join("outputs");
            let initial_manifest = native_manifest(&initial);
            let output_manifest = native_manifest(&output);
            let values = Values {
                weights: native_words(&initial, &initial_manifest, "[0]"),
                gradients: native_words(&output, &output_manifest, "[1]"),
                m0: native_words(&initial, &initial_manifest, "[1].inner_state[1].mu"),
                v0: native_words(&initial, &initial_manifest, "[1].inner_state[1].nu"),
                counters: [
                    native_scalar(&initial, &initial_manifest, "[1].count"),
                    native_scalar(
                        &initial,
                        &initial_manifest,
                        "[1].hyperparams_states['learning_rate'].count",
                    ),
                    native_scalar(&initial, &initial_manifest, "[1].inner_state[1].count"),
                ],
                learning_rate: native_scalar(
                    &initial,
                    &initial_manifest,
                    "[1].hyperparams['learning_rate']",
                ),
            };
            assert!(values.m0.iter().any(|&word| word & 0x7fff_ffff != 0));
            assert!(values.v0.iter().any(|&word| word & 0x7fff_ffff != 0));
            assert_eq!(values.counters, [1; 3]);
            let evaluated = recipe.graph.eval(&values.ordered().unwrap()).unwrap();
            for (name, ids, prefix) in [
                ("m", &recipe.outputs.m1, "[3].inner_state[1].mu"),
                ("v", &recipe.outputs.v1, "[3].inner_state[1].nu"),
                ("update", &recipe.outputs.update, "[4]"),
                ("master", &recipe.outputs.weights1, "[2]"),
            ] {
                let expected = native_words(&output, &output_manifest, prefix);
                assert_eq!(ids.len(), expected.len());
                for (coordinate, (&id, &want)) in ids.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        evaluated[id], want,
                        "{fixture} second {name} coordinate {coordinate}"
                    );
                }
            }
            for (id, path) in recipe.outputs.counters.iter().zip([
                "[3].count",
                "[3].hyperparams_states['learning_rate'].count",
                "[3].inner_state[1].count",
            ]) {
                assert_eq!(
                    evaluated[*id],
                    native_scalar(&output, &output_manifest, path)
                );
                assert_eq!(evaluated[*id], 2);
            }
            assert_eq!(
                evaluated[recipe.outputs.learning_rate],
                native_scalar(
                    &output,
                    &output_manifest,
                    "[3].hyperparams['learning_rate']"
                )
            );
        }
    }
}
