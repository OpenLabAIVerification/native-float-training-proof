//! Dynamic standard FP8 conversions for the frozen tiny792 CPU recipe.
//!
//! The cast relation is finite clip-to-format-maximum followed by nearest/even
//! rounding, with both signs of zero preserved. Its result is the exact FP32
//! expansion of the FP8 value; every finite E4M3FN/E5M2 value is also an exact
//! BF16 value, matching the CPU's FP8 -> BF16 -> FP32 dot operands.
//! Quantization's preceding scale cast, reciprocal, multiply, BF16 rounding,
//! and clipping are separate graph operations, not a direct x/scale shortcut.
use super::{
    arithmetic::Circuit,
    fp32_graph::{self, Graph, Node, NodeId, Op},
};
use crate::adamw_ssa::WordWires;
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use std::sync::OnceLock;

pub const CAST_POLICY: &[u8] = b"tiny792-finite-standard-fp8-expanded-v1;e4m3fn-or-e5m2;clip-to-finite-maximum;round-nearest-even;signed-zero;exact-bf16-fp32-expansion;integer-interval-gates\0";
pub type Error = fp32_graph::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fp8Format {
    E4M3Fn = 0,
    E5M2 = 1,
}
impl Fp8Format {
    fn fraction_bits(self) -> u32 {
        match self {
            Self::E4M3Fn => 3,
            Self::E5M2 => 2,
        }
    }
    fn bias(self) -> i32 {
        match self {
            Self::E4M3Fn => 7,
            Self::E5M2 => 15,
        }
    }
    pub fn maximum_code(self) -> u8 {
        match self {
            Self::E4M3Fn => 126,
            Self::E5M2 => 123,
        }
    }
    pub fn maximum_bits(self) -> u32 {
        match self {
            Self::E4M3Fn => 0x43e0_0000,
            Self::E5M2 => 0x4760_0000,
        }
    }
    fn unit_exponent(self) -> i32 {
        1 - self.bias() - self.fraction_bits() as i32
    }
}

fn units(format: Fp8Format, code: u8) -> u64 {
    let p = format.fraction_bits();
    let exponent = u32::from(code) >> p;
    let fraction = u64::from(code) & ((1 << p) - 1);
    if exponent == 0 {
        fraction
    } else {
        ((1 << p) + fraction) << (exponent - 1)
    }
}
fn dyadic_bits(n: u64, power: i32) -> u32 {
    if n == 0 {
        return 0;
    }
    let leading = 63 - n.leading_zeros();
    let exponent = leading as i32 + power;
    debug_assert!((-126..=127).contains(&exponent));
    let significand = if leading > 23 {
        debug_assert_eq!(n & ((1u64 << (leading - 23)) - 1), 0);
        (n >> (leading - 23)) as u32
    } else {
        (n << (23 - leading)) as u32
    };
    (((exponent + 127) as u32) << 23) | (significand & 0x7f_ffff)
}
/// Exact finite FP8 byte decoding, including signed zero. Reserved/nonfinite
/// codes are rejected; they are never valid outputs of the saturated relation.
pub fn decode_bits(format: Fp8Format, code: u8) -> Result<u32, Error> {
    let magnitude = code & 127;
    if magnitude > format.maximum_code() {
        return Err(Error::Graph("non-finite FP8 code"));
    }
    Ok(
        dyadic_bits(units(format, magnitude), format.unit_exponent())
            | (u32::from(code & 128) << 24),
    )
}
fn build_intervals(format: Fp8Format) -> (Vec<u32>, Vec<u32>) {
    let count = usize::from(format.maximum_code()) + 1;
    let lower = (0..count)
        .map(|j| {
            if j == 0 {
                0
            } else {
                let midpoint = dyadic_bits(
                    units(format, j as u8 - 1) + units(format, j as u8),
                    format.unit_exponent() - 1,
                );
                midpoint + (j as u32 & 1)
            }
        })
        .collect();
    let upper = (0..count)
        .map(|j| {
            // Native clip saturates every finite larger input before casting.
            if j + 1 == count {
                0x7f7f_ffff
            } else {
                let midpoint = dyadic_bits(
                    units(format, j as u8) + units(format, j as u8 + 1),
                    format.unit_exponent() - 1,
                );
                midpoint - (j as u32 & 1)
            }
        })
        .collect();
    (lower, upper)
}
fn intervals(format: Fp8Format) -> &'static (Vec<u32>, Vec<u32>) {
    static E4: OnceLock<(Vec<u32>, Vec<u32>)> = OnceLock::new();
    static E5: OnceLock<(Vec<u32>, Vec<u32>)> = OnceLock::new();
    match format {
        Fp8Format::E4M3Fn => E4.get_or_init(|| build_intervals(format)),
        Fp8Format::E5M2 => E5.get_or_init(|| build_intervals(format)),
    }
}
pub fn code_hint(format: Fp8Format, raw: u32) -> Result<u8, Error> {
    if raw & 0x7fff_ffff > 0x7f7f_ffff {
        return Err(Error::Graph("FP8 cast requires finite word"));
    }
    let (lower, _) = intervals(format);
    let index = lower
        .partition_point(|&bound| bound <= (raw & 0x7fff_ffff))
        .saturating_sub(1);
    Ok(index as u8 | ((raw >> 24) as u8 & 128))
}
/// Witness hint only. The verifier uses the independently rebuilt gates below.
pub fn cast_hint(format: Fp8Format, raw: u32) -> Result<u32, Error> {
    decode_bits(format, code_hint(format, raw)?)
}

fn boolean(c: &mut Circuit, value: bool) -> usize {
    let wire = c.alloc(B::from(u32::from(value)));
    c.assert_product(
        vec![(wire, B::one())],
        vec![(wire, B::one()), (0, -B::one())],
        vec![],
    );
    wire
}
fn word(c: &mut Circuit, raw: u32) -> WordWires {
    let value = c.alloc(B::from(raw));
    let bits = std::array::from_fn(|shift| boolean(c, raw >> shift & 1 != 0));
    let mut equation = vec![(value, -B::one())];
    equation.extend(
        bits.iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift))),
    );
    c.assert_zero(equation);
    WordWires { raw: value, bits }
}
fn range32(c: &mut Circuit, raw: u32) -> usize {
    let value = c.alloc(B::from(raw));
    let mut equation = vec![(value, -B::one())];
    for shift in [0, 8, 16, 24] {
        let byte = c.alloc(B::from((raw >> shift) & 255));
        c.program.byte_queries.push(byte);
        equation.push((byte, B::from(1u64 << shift)));
    }
    c.assert_zero(equation);
    value
}

/// Append independently constrained finite saturation, sign, exact RNE interval
/// and exact decoding. `input_raw` and `output_raw` are witness hints only;
/// changing either cannot change any coefficient, branch, or source-wire map.
/// No host range or float predicate is accepted as an arithmetic condition.
pub fn append_cast(
    c: &mut Circuit,
    input: &WordWires,
    format: Fp8Format,
    input_raw: u32,
    output_raw: u32,
) -> Result<WordWires, Error> {
    if input.raw >= c.witness.len() || input.bits.iter().any(|&wire| wire >= c.witness.len()) {
        return Err(Error::Graph("FP8 input word shape"));
    }
    for &wire in &input.bits {
        c.assert_product(
            vec![(wire, B::one())],
            vec![(wire, B::one()), (0, -B::one())],
            vec![],
        );
    }
    let mut linked = vec![(input.raw, -B::one())];
    linked.extend(
        input
            .bits
            .iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift))),
    );
    c.assert_zero(linked);
    let magnitude = c.linear(
        input.bits[..31]
            .iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift)))
            .collect(),
    );
    let (lower, upper) = intervals(format);
    let hint_index =
        usize::from(code_hint(format, input_raw).unwrap_or(format.maximum_code()) & 127);
    let selectors = (0..lower.len())
        .map(|index| boolean(c, index == hint_index))
        .collect::<Vec<_>>();
    let mut exactly_one = vec![(0, -B::one())];
    exactly_one.extend(selectors.iter().map(|&wire| (wire, B::one())));
    c.assert_zero(exactly_one);
    let lo = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(index, &wire)| (wire, B::from(lower[index])))
            .collect(),
    );
    let hi = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(index, &wire)| (wire, B::from(upper[index])))
            .collect(),
    );
    let magnitude_hint = input_raw & 0x7fff_ffff;
    let low_slack = range32(c, magnitude_hint.wrapping_sub(lower[hint_index]));
    let high_slack = range32(c, upper[hint_index].wrapping_sub(magnitude_hint));
    // All terms are <2^33. Negative interval slacks cannot be represented by
    // modular aliases once their four byte memberships are checked.
    c.assert_zero(vec![
        (magnitude, B::one()),
        (lo, -B::one()),
        (low_slack, -B::one()),
    ]);
    c.assert_zero(vec![
        (magnitude, B::one()),
        (high_slack, B::one()),
        (hi, -B::one()),
    ]);
    let output = word(c, output_raw);
    let mut decoded = vec![
        (output.raw, -B::one()),
        (input.bits[31], B::from(1u64 << 31)),
    ];
    decoded.extend(selectors.iter().enumerate().map(|(index, &wire)| {
        (
            wire,
            B::from(decode_bits(format, index as u8).expect("finite format code")),
        )
    }));
    c.assert_zero(decoded);
    Ok(output)
}

/// The scalar and batched paths use the exact same guarded scale operations.
fn append_scale_reciprocal(graph: &mut Graph, scale: NodeId, zero: NodeId, one: NodeId) -> NodeId {
    let scale = graph.bf16_cast(scale);
    let scale = graph.flush(scale);
    let positive = graph.less(zero, scale);
    let positive = graph.assert_equal(positive, one);
    // Keep the positivity assertion in the returned dependency closure when
    // the surrounding graph is pruned/partitioned into arithmetic packets.
    let scale = graph.select(positive, scale, scale);
    let reciprocal = graph.operation_simplified(Op::Div, one, Some(scale), None);
    graph.flush(reciprocal)
}

fn append_scaled_product(graph: &mut Graph, input: NodeId, reciprocal: NodeId) -> NodeId {
    let product = graph.operation_simplified(Op::Mul, input, Some(reciprocal), None);
    let product = graph.flush(product);
    graph.bf16_cast(product)
}

fn append_clip(graph: &mut Graph, scaled: NodeId, maximum: NodeId, minimum: NodeId) -> NodeId {
    let too_low = graph.less(scaled, minimum);
    let lower = graph.select(too_low, minimum, scaled);
    let lower = graph.bf16_cast(lower);
    let too_high = graph.less(maximum, lower);
    let upper = graph.select(too_high, maximum, lower);
    graph.bf16_cast(upper)
}

/// Append the pinned optimized-HLO pre-cast quantization sequence. The supplied
/// scale is the updated FP32 scale; its BF16 view is proved positive. All graph
/// arithmetic and BF16 intermediates must be finite; tiny792's fresh trace meets
/// this explicit domain. Overflow/Inf/NaN and zero-after-FTZ scales are rejected.
/// The returned word is ready for `Graph::fp8_cast(..., format)`.
pub fn append_scaled_input(
    graph: &mut Graph,
    input: NodeId,
    scale: NodeId,
    format: Fp8Format,
) -> NodeId {
    // Keep this scalar builder's historical node order intact. The batched
    // builder below shares only identical setup nodes across actual uses.
    let zero = graph.constant(0);
    let one = graph.constant(0x3f80_0000);
    let input = graph.bf16_cast(input);
    let input = graph.flush(input);
    let reciprocal = append_scale_reciprocal(graph, scale, zero, one);
    let scaled = append_scaled_product(graph, input, reciprocal);
    let maximum = graph.constant(format.maximum_bits());
    let minimum = graph.constant(format.maximum_bits() | 0x8000_0000);
    append_clip(graph, scaled, maximum, minimum)
}

/// Append native dynamic BF16-compute quantization and return its exact decoded
/// FP32 dot operand. The scale remains a private input or earlier graph node.
pub fn append_quantize(
    graph: &mut Graph,
    input: NodeId,
    scale: NodeId,
    format: Fp8Format,
) -> NodeId {
    let clipped = append_scaled_input(graph, input, scale, format);
    graph.fp8_cast(clipped, format)
}

/// Quantize one tensor using one shared copy of its actual scale setup.
///
/// Scale conversion, its positive-after-FTZ guard, reciprocal rounding and
/// clipping constants are identical for every tensor element. Sharing these
/// deterministic nodes does not move any per-element multiply, BF16 rounding
/// or FP8 conversion, and every returned output still depends on the complete
/// scale guard through the reciprocal. No scale-equals-one shortcut is used.
/// An immediately preceding BF16 cast is retained and reused: casting its
/// finite BF16 result to BF16 again is an exact identity, including signed zero.
/// An empty tensor adds no obligations, matching an empty scalar-builder map.
pub fn append_quantize_batch(
    graph: &mut Graph,
    input: &[NodeId],
    scale: NodeId,
    format: Fp8Format,
) -> Result<Vec<NodeId>, Error> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if scale >= graph.nodes.len() || input.iter().any(|&id| id >= graph.nodes.len()) {
        return Err(Error::Graph("FP8 quantization batch source node"));
    }
    let zero = graph.constant(0);
    let one = graph.constant(0x3f80_0000);
    let reciprocal = append_scale_reciprocal(graph, scale, zero, one);
    let maximum = graph.constant(format.maximum_bits());
    let minimum = graph.constant(format.maximum_bits() | 0x8000_0000);
    Ok(input
        .iter()
        .map(|&id| {
            let input = if matches!(graph.nodes[id], Node::Bf16Cast { .. }) {
                id
            } else {
                graph.bf16_cast(id)
            };
            let input = graph.flush(input);
            let scaled = append_scaled_product(graph, input, reciprocal);
            let clipped = append_clip(graph, scaled, maximum, minimum);
            graph.fp8_cast(clipped, format)
        })
        .collect())
}
