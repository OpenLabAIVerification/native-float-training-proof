//! Native FP8 metadata overwrites for the seven active projections and the
//! inactive, untied output head. The original `append` retains its exact
//! first-step profile; separate carried-second entry points reduce every old
//! history word and share updated scales with the actual quantizers.
//!
//! The recorded history kernels rotate left by one and overwrite slot zero
//! with max(abs(BF16 operand)). ARM FMAX flushes subnormal operands; every
//! comparison result is copied to BF16. On finite nonnegative BF16 values max
//! is associative, so the native unrolled reduction has the same result as
//! this fold. No floating-point sum or alternate FP8 quantizer is involved.
//!
//! Every original raw state word is checked: scales are exactly +1 and all
//! history words exactly +0. Consequently the native old-history maximum is
//! +0 and its scale selection takes reciprocal(reciprocal(BF16 old_scale)).
//! The unselected division of the FP8 bound by zero is omitted. This branch
//! specialization is valid only with the fresh checks retained below.
use super::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_linear_graph::Projection,
};

pub const HISTORY_WORDS: usize = 1024;
pub const STATE_WORDS: usize = 3 + 3 * HISTORY_WORDS;
pub const HISTORY_OFFSETS: [usize; 3] = [3, 1027, 2051];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Active(Projection),
    InactiveHead,
}

#[derive(Clone, Debug)]
pub struct Outputs {
    /// Public storage order: three scales, input history, incoming-gradient
    /// history, kernel history. These are FP32 storage words, not FP8 codes.
    pub overwrite: Vec<NodeId>,
    /// Input, incoming-gradient, kernel, in that order.
    pub amax: [NodeId; 3],
    pub scales: [NodeId; 3],
}

fn native_div(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let a = graph.flush(a);
    let b = graph.flush(b);
    let result = graph.operation_simplified(Op::Div, a, Some(b), None);
    graph.flush(result)
}

// Both arguments are finite and nonnegative after operand FABS/FTZ. Keeping
// the first argument on ties implements +0 for both signed input zero cases.
fn maximum_nonnegative(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let a = graph.flush(a);
    let b = graph.flush(b);
    let less = graph.less(a, b);
    let result = graph.select(less, b, a);
    graph.bf16_cast(result)
}

fn operand_amax(graph: &mut Graph, source: &[NodeId], zero: NodeId) -> NodeId {
    let minus_one = graph.constant((-1f32).to_bits());
    let mut result = zero;
    for &id in source {
        let copied = graph.bf16_cast(id);
        let copied = graph.flush(copied);
        let negative = graph.less(copied, zero);
        // FABS is exact here: a multiplication by -1 changes the sign bit
        // of each finite nonzero BF16 value and cannot overflow or round.
        let negated = graph.operation_simplified(Op::Mul, minus_one, Some(copied), None);
        let negated = graph.flush(negated);
        let magnitude = graph.select(negative, negated, copied);
        let magnitude = graph.bf16_cast(magnitude);
        result = maximum_nonnegative(graph, result, magnitude);
    }
    result
}

/// Appends all 3075 overwrite values and authenticates the fresh raw state.
/// Active operands are the actual prequantizer input, master compute view,
/// and incoming adjoint, before FP8 clipping/conversion. InactiveHead has no
/// such operands and requires all three operand slices to be empty.
pub fn append(
    graph: &mut Graph,
    initial_state: &[NodeId],
    input: &[NodeId],
    weight: &[NodeId],
    incoming_dy: &[NodeId],
    mode: Mode,
) -> Result<Outputs, Error> {
    let shapes_match = match mode {
        Mode::Active(projection) => {
            let (m, n, k) = projection.dimensions();
            input.len() == m * k && weight.len() == n * k && incoming_dy.len() == m * n
        }
        Mode::InactiveHead => input.is_empty() && weight.is_empty() && incoming_dy.is_empty(),
    };
    if initial_state.len() != STATE_WORDS
        || !shapes_match
        || initial_state
            .iter()
            .chain(input)
            .chain(weight)
            .chain(incoming_dy)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny fresh FP8 metadata shape or node"));
    }
    let zero = graph.constant(0);
    let one = graph.constant(1f32.to_bits());
    let checked: Vec<_> = initial_state
        .iter()
        .enumerate()
        .map(|(index, &id)| graph.assert_equal(id, if index < 3 { one } else { zero }))
        .collect();
    let active = matches!(mode, Mode::Active(_));
    // A scale-only extracted component must retain the zero-history premise
    // used to specialize the native scale selection, including the old slot
    // subsequently overwritten by the current amax.
    let history_guards: [NodeId; 3] = std::array::from_fn(|index| {
        let offset = HISTORY_OFFSETS[index];
        checked[offset..offset + HISTORY_WORDS]
            .iter()
            .fold(zero, |guard, &word| graph.assert_equal(word, guard))
    });
    let scales = std::array::from_fn(|index| {
        if active {
            let copy = graph.bf16_cast(checked[index]);
            let fresh = graph.eq_bits(history_guards[index], zero);
            let copy = graph.select(fresh, copy, history_guards[index]);
            let reciprocal = native_div(graph, one, copy);
            native_div(graph, one, reciprocal)
        } else {
            // Inactive custom-VJP metadata is the zero cotangent. Retain the
            // original-scale fresh check even when extracting this output.
            let valid = graph.eq_bits(checked[index], one);
            graph.select(valid, zero, checked[index])
        }
    });
    let sources = [input, incoming_dy, weight];
    let amax = std::array::from_fn(|index| {
        let old_overwritten = checked[HISTORY_OFFSETS[index] + 1];
        if active {
            let current = operand_amax(graph, sources[index], zero);
            // The native overwritten old slot has no numerical contribution,
            // but its exact fresh check must survive extraction of this word.
            maximum_nonnegative(graph, current, old_overwritten)
        } else {
            old_overwritten
        }
    });
    let mut overwrite = Vec::with_capacity(STATE_WORDS);
    overwrite.extend(scales);
    for (index, &offset) in HISTORY_OFFSETS.iter().enumerate() {
        overwrite.push(amax[index]);
        for position in 1..HISTORY_WORDS {
            // The actual frozen roll is [old[1..], old[0]], not a right roll.
            // BF16(+0) widened back to FP32 is exactly checked(+0).
            overwrite.push(checked[offset + (position + 1) % HISTORY_WORDS]);
        }
    }
    Ok(Outputs {
        overwrite,
        amax,
        scales,
    })
}

fn carried_state_shape(graph: &Graph, initial_state: &[NodeId]) -> Result<(), Error> {
    if initial_state.len() != STATE_WORDS || initial_state.iter().any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph(
            "tiny carried-second FP8 metadata state shape or node",
        ));
    }
    Ok(())
}

/// Computes the scales that must drive the carried-second forward and backward
/// quantizers. Every old history word participates in the reduction, including
/// slot one, which the subsequent left roll and current-amax update discard.
/// The raw state is FP32 storage; the pinned model takes BF16 compute views.
///
/// The graph's arithmetic relation admits only finite words and finite rounded
/// intermediates. Thus native `isfinite(amax)` is true throughout this admitted
/// domain. A zero/nonpositive history maximum selects reciprocal(old_scale),
/// using a safe denominator for the unselected `fp8_max / amax` expression.
/// Quantization separately proves that the updated BF16 scale is positive.
pub fn append_carried_scales(
    graph: &mut Graph,
    initial_state: &[NodeId],
    mode: Mode,
) -> Result<[NodeId; 3], Error> {
    carried_state_shape(graph, initial_state)?;
    let zero = graph.constant(0);
    let one = graph.constant(1f32.to_bits());
    if mode == Mode::InactiveHead {
        // The untied head's entire state was overwritten by zero cotangents
        // at step one. Retain every check even in an extracted scale closure.
        let guard = initial_state
            .iter()
            .fold(zero, |guard, &word| graph.assert_equal(word, guard));
        return Ok([guard; 3]);
    }
    let scales = std::array::from_fn(|index| {
        let offset = HISTORY_OFFSETS[index];
        let mut old_amax = zero;
        for &word in &initial_state[offset..offset + HISTORY_WORDS] {
            let view = graph.bf16_cast(word);
            old_amax = maximum_nonnegative(graph, old_amax, view);
        }
        // Starting the reduction at zero also handles nonpositive histories:
        // their native maximum follows the same old-scale fallback. Histories
        // produced by native operand amax are nonnegative in the first place.
        let positive_amax = graph.less(zero, old_amax);
        let denominator = graph.select(positive_amax, old_amax, one);
        let maximum = graph.constant(if index == 1 {
            57344f32.to_bits() // E5M2 incoming-gradient quantizer
        } else {
            448f32.to_bits() // E4M3FN input/kernel quantizers
        });
        let sf = native_div(graph, maximum, denominator);
        let old_scale = graph.bf16_cast(initial_state[index]);
        let reciprocal = native_div(graph, one, old_scale);
        let sf = graph.select(positive_amax, sf, reciprocal);
        native_div(graph, one, sf)
    });
    Ok(scales)
}

/// Full carried-second metadata update. This convenience entry point computes
/// scales itself; the model builder uses `append_carried_second_with_scales`
/// to share the exact earlier scale nodes that drive its quantizers.
pub fn append_carried_second(
    graph: &mut Graph,
    initial_state: &[NodeId],
    input: &[NodeId],
    weight: &[NodeId],
    incoming_dy: &[NodeId],
    mode: Mode,
) -> Result<Outputs, Error> {
    let scales = append_carried_scales(graph, initial_state, mode)?;
    append_carried_second_with_scales(
        graph,
        initial_state,
        input,
        weight,
        incoming_dy,
        mode,
        scales,
    )
}

/// Appends the 3075 FP32 storage overwrite words while reusing the scales
/// returned by `append_carried_scales` for this state and mode. The verifier's
/// model builder owns this wiring; callers must supply those same nodes, not
/// the old scales or independently supplied values.
pub fn append_carried_second_with_scales(
    graph: &mut Graph,
    initial_state: &[NodeId],
    input: &[NodeId],
    weight: &[NodeId],
    incoming_dy: &[NodeId],
    mode: Mode,
    updated_scales: [NodeId; 3],
) -> Result<Outputs, Error> {
    carried_state_shape(graph, initial_state)?;
    let shapes_match = match mode {
        Mode::Active(projection) => {
            let (m, n, k) = projection.dimensions();
            input.len() == m * k && weight.len() == n * k && incoming_dy.len() == m * n
        }
        Mode::InactiveHead => input.is_empty() && weight.is_empty() && incoming_dy.is_empty(),
    };
    if !shapes_match
        || input
            .iter()
            .chain(weight)
            .chain(incoming_dy)
            .chain(&updated_scales)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph(
            "tiny carried-second FP8 metadata operand shape or node",
        ));
    }
    let zero = graph.constant(0);
    if mode == Mode::InactiveHead {
        let guard = initial_state
            .iter()
            .chain(&updated_scales)
            .fold(zero, |guard, &word| graph.assert_equal(word, guard));
        return Ok(Outputs {
            overwrite: vec![guard; STATE_WORDS],
            amax: [guard; 3],
            scales: [guard; 3],
        });
    }
    let sources = [input, incoming_dy, weight];
    let amax = std::array::from_fn(|index| operand_amax(graph, sources[index], zero));
    let mut overwrite = Vec::with_capacity(STATE_WORDS);
    overwrite.extend(updated_scales);
    for (index, &offset) in HISTORY_OFFSETS.iter().enumerate() {
        overwrite.push(amax[index]);
        for position in 1..HISTORY_WORDS {
            // roll(-1) = [old[1..], old[0]], then overwrite position zero.
            // These copies preserve the old BF16 words, including subnormals;
            // FTZ is applied to FMAX/arithmetic operands, not storage copies.
            let old = initial_state[offset + (position + 1) % HISTORY_WORDS];
            overwrite.push(graph.bf16_cast(old));
        }
    }
    Ok(Outputs {
        overwrite,
        amax,
        scales: updated_scales,
    })
}

#[cfg(test)]
mod carried_tests {
    use super::*;

    #[test]
    fn operand_amax_exact_negation_preserves_declared_eight_value_pattern() {
        let mut graph = Graph::new(8);
        let zero = graph.constant(0);
        let out = operand_amax(&mut graph, &(0..8).collect::<Vec<_>>(), zero);
        graph.outputs = vec![out];
        let words = [
            (-2.25f32).to_bits(),
            1.5f32.to_bits(),
            0x8000_0000,
            1,
            8f32.to_bits(),
            (-7f32).to_bits(),
            0,
            3f32.to_bits(),
        ];
        assert_eq!(graph.eval(&words).unwrap()[out], 8f32.to_bits());
        let negations = graph
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n,
                    super::super::fp32_graph::Node::NativeUnary {
                        op: super::super::fp32_graph::NativeUnary::Negate,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(negations, 8);
        assert!(!graph.nodes.iter().any(|n| matches!(
            n,
            super::super::fp32_graph::Node::Operation { op: Op::Mul, .. }
        )));
        let compiled = graph.compile(&words).unwrap();
        compiled.circuit.check().unwrap();
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.output_words[0].raw] += crate::goldilocks::Goldilocks::from(1u64);
        assert!(bad.check().is_err());
        println!(
            "amax8_shape wires={} linear={} mul={} bytes={}",
            compiled.circuit.program.wires,
            compiled.circuit.program.linear.len(),
            compiled.circuit.program.mul.len(),
            compiled.circuit.program.byte_queries.len()
        );
    }

    #[test]
    fn carried_scales_match_all_twenty_one_ordinary_native_second_step_words() {
        // Unchanged native ordinary repetition-00: step-one saved amax words
        // and step-two saved FP32 scales. These are numerical reference words,
        // not values supplied to the approved graph by the verifier.
        for (projection, old_amax, expected) in [
            (
                Projection::Query,
                [0x4002_0000, 0x3e0d_0000, 0x3f7b_0000],
                [0x3b94_9249, 0x3621_2492, 0x3b0f_6db7],
            ),
            (
                Projection::Key,
                [0x4002_0000, 0x3e03_0000, 0x3f42_0000],
                [0x3b94_9249, 0x3615_b6dc, 0x3add_b6dc],
            ),
            (
                Projection::Value,
                [0x4002_0000, 0x3e2a_0000, 0x3f35_0000],
                [0x3b94_9249, 0x3642_4924, 0x3ace_db6d],
            ),
            (
                Projection::AttentionOutput,
                [0x3fb5_0000, 0x3eb2_0000, 0x3f40_0000],
                [0x3b4e_db6d, 0x36cb_6db6, 0x3adb_6db7],
            ),
            (
                Projection::Gate,
                [0x400b_0000, 0x3e2f_0000, 0x3f7e_0000],
                [0x3b9e_db6e, 0x3648_0000, 0x3b11_2492],
            ),
            (
                Projection::Up,
                [0x400b_0000, 0x3ea4_0000, 0x3f6f_0000],
                [0x3b9e_db6e, 0x36bb_6db7, 0x3b08_9249],
            ),
            (
                Projection::Down,
                [0x4019_0000, 0x3e76_0000, 0x3f1c_0000],
                [0x3bae_db6d, 0x368c_9249, 0x3ab2_4924],
            ),
        ] {
            let mut graph = Graph::new(STATE_WORDS);
            let state = (0..STATE_WORDS).collect::<Vec<_>>();
            let scales =
                append_carried_scales(&mut graph, &state, Mode::Active(projection)).unwrap();
            graph.outputs = scales.to_vec();
            let mut words = vec![0; STATE_WORDS];
            words[..3].fill(1f32.to_bits());
            for (offset, value) in HISTORY_OFFSETS.into_iter().zip(old_amax) {
                words[offset] = value;
            }
            let values = graph.eval(&words).unwrap();
            assert_eq!(scales.map(|id| values[id]), expected, "{projection:?}");
        }
    }

    #[test]
    fn carried_scales_reduce_every_history_word_and_keep_zero_fallback() {
        let mut graph = Graph::new(STATE_WORDS);
        let state = (0..STATE_WORDS).collect::<Vec<_>>();
        let scales =
            append_carried_scales(&mut graph, &state, Mode::Active(Projection::Query)).unwrap();
        graph.outputs = scales.to_vec();
        let mut words = vec![0; STATE_WORDS];
        words[..3].fill(1f32.to_bits());
        let evaluated = graph.eval(&words).unwrap();
        assert_eq!(scales.map(|id| evaluated[id]), [1f32.to_bits(); 3]);
        for history in 0..3 {
            let extracted = graph.subgraph(&[scales[history]]).unwrap();
            assert_eq!(extracted.input_indices.len(), HISTORY_WORDS + 1);
            assert!(extracted.input_indices.contains(&history));
            let offset = HISTORY_OFFSETS[history];
            assert!(
                (offset..offset + HISTORY_WORDS)
                    .all(|word| extracted.input_indices.contains(&word))
            );
            let maximum = if history == 1 { 57344f32 } else { 448f32 };
            for position in [0, 1, 511, 1023] {
                words[offset + position] = 9f32.to_bits();
                let evaluated = graph.eval(&words).unwrap();
                assert_eq!(
                    evaluated[scales[history]],
                    (1f32 / (maximum / 9f32)).to_bits()
                );
                words[offset + position] = 0;
            }
        }
    }

    #[test]
    fn carried_history_roll_uses_bf16_views_and_discards_only_old_slot_one() {
        let mut graph = Graph::new(STATE_WORDS);
        let state = (0..STATE_WORDS).collect::<Vec<_>>();
        let (m, n, k) = Projection::Query.dimensions();
        let input_word = graph.constant((-3f32).to_bits());
        let weight_word = graph.constant(7f32.to_bits());
        let dy_word = graph.constant((-5f32).to_bits());
        let output = append_carried_second(
            &mut graph,
            &state,
            &vec![input_word; m * k],
            &vec![weight_word; n * k],
            &vec![dy_word; m * n],
            Mode::Active(Projection::Query),
        )
        .unwrap();
        graph.outputs = output.overwrite.clone();
        let mut words = vec![0; STATE_WORDS];
        words[..3].fill(1f32.to_bits());
        for &offset in &HISTORY_OFFSETS {
            words[offset] = 2f32.to_bits();
            words[offset + 1] = 9f32.to_bits();
            words[offset + 2] = 4f32.to_bits() + 1; // storage low bits round away
            words[offset + 3] = 0x0001_0000; // copied BF16 subnormal survives
            words[offset + 1023] = 5f32.to_bits();
        }
        let evaluated = graph.eval(&words).unwrap();
        assert_eq!(
            output.amax.map(|id| evaluated[id]),
            [3f32, 5f32, 7f32].map(f32::to_bits)
        );
        for (history, &offset) in HISTORY_OFFSETS.iter().enumerate() {
            let maximum = if history == 1 { 57344f32 } else { 448f32 };
            assert_eq!(
                evaluated[output.scales[history]],
                (1f32 / (maximum / 9f32)).to_bits()
            );
            assert_eq!(evaluated[output.overwrite[offset + 1]], 4f32.to_bits());
            assert_eq!(evaluated[output.overwrite[offset + 2]], 0x0001_0000);
            assert_eq!(evaluated[output.overwrite[offset + 1022]], 5f32.to_bits());
            assert_eq!(evaluated[output.overwrite[offset + 1023]], 2f32.to_bits());
        }
    }

    #[test]
    fn carried_inactive_head_authenticates_and_overwrites_all_zero_words() {
        let mut graph = Graph::new(STATE_WORDS);
        let state = (0..STATE_WORDS).collect::<Vec<_>>();
        let output =
            append_carried_second(&mut graph, &state, &[], &[], &[], Mode::InactiveHead).unwrap();
        graph.outputs = output.overwrite.clone();
        let mut words = vec![0; STATE_WORDS];
        let evaluated = graph.eval(&words).unwrap();
        assert_eq!(output.overwrite.len(), STATE_WORDS);
        assert!(output.overwrite.iter().all(|&id| evaluated[id] == 0));
        for index in [0, 1, 2, 3, 4, 1026, 1027, 2050, 2051, 3074] {
            words[index] = 0x8000_0000;
            assert!(graph.eval(&words).is_err(), "word {index}");
            words[index] = 0;
        }
    }
}
