//! Precision-independent layer recipes built from declared binary32 operations.
//!
//! These helpers consume raw FP32 word nodes. A surrounding approved recipe must
//! authenticate source-format conversion (FP8/BF16/FP32), parameters and token IDs.
//! Every reduction starts at +0 and proceeds in increasing source-index order.
//! No helper claims agreement with a vendor kernel or chooses an exp/log recipe.
use super::fp32_graph::{Graph, NodeId, Op};

/// Resource bound for these correctness-oriented graph builders, not a model
/// architecture or a claim that a graph of this size is practical to prove.
pub const MAX_LAYER_ELEMENTS: usize = 1 << 20;
/// The selector is intentionally restricted to a tiny correctness vocabulary.
/// A large private indexed-selection construction is a separate scaling task.
pub const MAX_EMBEDDING_VOCABULARY: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape(&'static str),
    Node,
    Literal(&'static str),
}

/// The public recipe must choose a reduction rule; neither is a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulOrder {
    /// Round the product, then round its addition to the accumulator.
    SeparateMulAdd,
    /// Round the fused product-plus-accumulator once per inner-loop index.
    Fma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    /// (x[0],x[1]), (x[2],x[3]), ...
    Adjacent,
    /// (x[0],x[D/2]), (x[1],x[D/2+1]), ...
    SplitHalf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmsNormViews {
    /// x multiplied by its row's inverse RMS, before the trainable gain.
    pub normalized: Vec<NodeId>,
    /// One FP32 `1 / sqrt(mean(x*x) + epsilon)` value per row.
    pub inverse: Vec<NodeId>,
    /// normalized values multiplied by the raw FP32 gain vector.
    pub output: Vec<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingViews {
    /// Ordered ID nodes are shared verbatim with the surrounding label recipe.
    /// Their raw words encode unsigned IDs, not the numeric floats 0.0,1.0,...
    pub ids: Vec<NodeId>,
    /// Row-major sequence-by-vocabulary encoded FP32 +0/+1 selector words.
    /// These nodes depend on the proved one-hot assertion for their position.
    pub selectors: Vec<NodeId>,
    pub output: Vec<NodeId>,
    pub sequence: usize,
    pub logical_vocabulary: usize,
    pub width: usize,
}

fn elements(rows: usize, cols: usize) -> Result<usize, Error> {
    rows.checked_mul(cols)
        .filter(|&n| rows > 0 && cols > 0 && n <= MAX_LAYER_ELEMENTS)
        .ok_or(Error::Shape("positive bounded dimensions"))
}

fn nodes(g: &Graph, values: &[NodeId]) -> Result<(), Error> {
    if values.iter().any(|&i| i >= g.nodes.len()) {
        return Err(Error::Node);
    }
    Ok(())
}

fn op(g: &mut Graph, kind: Op, a: NodeId, b: NodeId) -> NodeId {
    g.operation(kind, a, Some(b), None)
}

/// Row-major A[rows,inner] times B[inner,cols], with a pinned scalar reduction.
pub fn matmul(
    g: &mut Graph,
    a: &[NodeId],
    b: &[NodeId],
    rows: usize,
    inner: usize,
    cols: usize,
    order: MatmulOrder,
) -> Result<Vec<NodeId>, Error> {
    if a.len() != elements(rows, inner)? || b.len() != elements(inner, cols)? {
        return Err(Error::Shape("matmul operands"));
    }
    let n = elements(rows, cols)?;
    rows.checked_mul(inner)
        .and_then(|v| v.checked_mul(cols))
        .filter(|&v| v <= MAX_LAYER_ELEMENTS)
        .ok_or(Error::Shape("matmul scalar operation budget"))?;
    nodes(g, a)?;
    nodes(g, b)?;
    let zero = g.constant(0);
    let mut out = Vec::with_capacity(n);
    for row in 0..rows {
        for col in 0..cols {
            let mut acc = zero;
            for k in 0..inner {
                let (a, b) = (a[row * inner + k], b[k * cols + col]);
                acc = match order {
                    MatmulOrder::SeparateMulAdd => {
                        let product = op(g, Op::Mul, a, b);
                        op(g, Op::Add, acc, product)
                    }
                    MatmulOrder::Fma => g.operation(Op::Fma, a, Some(b), Some(acc)),
                };
            }
            out.push(acc);
        }
    }
    Ok(out)
}

/// RMSNorm with separate FP32 square/add reduction, divide by D, add epsilon,
/// sqrt, divide 1 by sqrt, multiply x by inverse, then multiply by gamma.
/// Epsilon is a public positive finite raw FP32 literal. Gamma is never rounded
/// to an execution-proxy grid here; its source conversion belongs to the caller.
pub fn rms_norm(
    g: &mut Graph,
    x: &[NodeId],
    gamma: &[NodeId],
    rows: usize,
    width: usize,
    epsilon_bits: u32,
) -> Result<RmsNormViews, Error> {
    if x.len() != elements(rows, width)? || gamma.len() != width {
        return Err(Error::Shape("RMSNorm operands"));
    }
    let epsilon = f32::from_bits(epsilon_bits);
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::Literal("positive finite epsilon"));
    }
    nodes(g, x)?;
    nodes(g, gamma)?;
    // width <= 2^20, so this public integer-to-FP32 literal is exact.
    let d = g.constant((width as f32).to_bits());
    let eps = g.constant(epsilon_bits);
    let zero = g.constant(0);
    let one = g.constant(1f32.to_bits());
    let mut normalized = Vec::with_capacity(x.len());
    let mut inverse = Vec::with_capacity(rows);
    let mut output = Vec::with_capacity(x.len());
    for row in 0..rows {
        let mut sum = zero;
        for k in 0..width {
            let a = x[row * width + k];
            let square = op(g, Op::Mul, a, a);
            sum = op(g, Op::Add, sum, square);
        }
        let mean = op(g, Op::Div, sum, d);
        let stabilized = op(g, Op::Add, mean, eps);
        let root = g.operation(Op::Sqrt, stabilized, None, None);
        let inv = op(g, Op::Div, one, root);
        inverse.push(inv);
        for k in 0..width {
            let value = op(g, Op::Mul, x[row * width + k], inv);
            normalized.push(value);
            output.push(op(g, Op::Mul, value, gamma[k]));
        }
    }
    Ok(RmsNormViews {
        normalized,
        inverse,
        output,
    })
}

pub fn residual_add(g: &mut Graph, a: &[NodeId], b: &[NodeId]) -> Result<Vec<NodeId>, Error> {
    if a.is_empty() || a.len() != b.len() || a.len() > MAX_LAYER_ELEMENTS {
        return Err(Error::Shape("residual operands"));
    }
    nodes(g, a)?;
    nodes(g, b)?;
    Ok(a.iter()
        .zip(b)
        .map(|(&a, &b)| op(g, Op::Add, a, b))
        .collect())
}

/// A view only: transposition copies node identities and performs no arithmetic.
pub fn transpose(a: &[NodeId], rows: usize, cols: usize) -> Result<Vec<NodeId>, Error> {
    if a.len() != elements(rows, cols)? {
        return Err(Error::Shape("transpose operand"));
    }
    Ok((0..cols)
        .flat_map(|col| (0..rows).map(move |row| a[row * cols + col]))
        .collect())
}

/// Apply a public, already materialized cos/sin table. Tables contain one pair
/// of finite FP32 literals per rotation pair per row. The recipe does NOT prove
/// that those literals approximate any mathematical angle or trigonometric
/// function: the verifier must approve them as part of the profile.
///
/// Every pair (a,b) is computed as (a*c - b*s, a*s + b*c), with four separately
/// rounded products and then a separately rounded subtraction/addition. No FMA
/// contraction is implicit. Pairing and literal order are explicit metadata.
pub fn rope(
    g: &mut Graph,
    x: &[NodeId],
    rows: usize,
    head_width: usize,
    cos_bits: &[u32],
    sin_bits: &[u32],
    pairing: RopePairing,
) -> Result<Vec<NodeId>, Error> {
    if head_width % 2 != 0 || x.len() != elements(rows, head_width)? {
        return Err(Error::Shape("RoPE even head width"));
    }
    let pairs = elements(rows, head_width / 2)?;
    if cos_bits.len() != pairs || sin_bits.len() != pairs {
        return Err(Error::Shape("RoPE literal tables"));
    }
    if cos_bits
        .iter()
        .chain(sin_bits)
        .any(|&bits| !f32::from_bits(bits).is_finite())
    {
        return Err(Error::Literal("finite RoPE literals"));
    }
    nodes(g, x)?;
    let mut out = x.to_vec();
    for row in 0..rows {
        for k in 0..head_width / 2 {
            let (a_index, b_index) = match pairing {
                RopePairing::Adjacent => (2 * k, 2 * k + 1),
                RopePairing::SplitHalf => (k, k + head_width / 2),
            };
            let (a_index, b_index) = (row * head_width + a_index, row * head_width + b_index);
            let c = g.constant(cos_bits[row * (head_width / 2) + k]);
            let s = g.constant(sin_bits[row * (head_width / 2) + k]);
            let ac = op(g, Op::Mul, x[a_index], c);
            let bs = op(g, Op::Mul, x[b_index], s);
            let as_ = op(g, Op::Mul, x[a_index], s);
            let bc = op(g, Op::Mul, x[b_index], c);
            out[a_index] = op(g, Op::Sub, ac, bs);
            out[b_index] = op(g, Op::Add, as_, bc);
        }
    }
    Ok(out)
}

/// Hidden ordered token selection for a TINY logical vocabulary. IDs are raw
/// unsigned u32 words; `1` is bits0x00000001, not the FP32 encoding of 1.0.
/// Exhaustive raw equality and a one-hot assertion enforce ID < logical_vocab.
/// Only logical rows are accepted, so any separately padded storage rows cannot
/// become token choices. Selection preserves the chosen row's raw bits, notably
/// -0; it does not multiply the table by a float selector and sum it.
pub fn embedding(
    g: &mut Graph,
    ids: &[NodeId],
    logical_table: &[NodeId],
    logical_vocabulary: usize,
    width: usize,
) -> Result<EmbeddingViews, Error> {
    if !(1..=MAX_EMBEDDING_VOCABULARY).contains(&logical_vocabulary)
        || ids.is_empty()
        || logical_table.len() != elements(logical_vocabulary, width)?
    {
        return Err(Error::Shape("tiny logical embedding table"));
    }
    elements(ids.len(), logical_vocabulary)?;
    elements(ids.len(), width)?;
    nodes(g, ids)?;
    nodes(g, logical_table)?;
    let zero = g.constant(0);
    let one = g.constant(1f32.to_bits());
    let literals: Vec<_> = (0..logical_vocabulary)
        .map(|id| g.constant(id as u32))
        .collect();
    let mut selectors = Vec::with_capacity(ids.len() * logical_vocabulary);
    let mut output = Vec::with_capacity(ids.len() * width);
    for &id in ids {
        let raw_selectors: Vec<_> = literals
            .iter()
            .map(|&literal| g.eq_bits(id, literal))
            .collect();
        let mut sum = zero;
        for &selector in &raw_selectors {
            sum = op(g, Op::Add, sum, selector);
        }
        let checked_one = g.assert_equal(sum, one);
        // Keep validity in the dependency cone even if the caller prunes to a
        // single gathered value or selector for a later backward/label packet.
        let guarded: Vec<_> = raw_selectors
            .iter()
            .map(|&selector| g.select(checked_one, selector, zero))
            .collect();
        for col in 0..width {
            let mut selected = zero;
            for row in 0..logical_vocabulary {
                selected = g.select(guarded[row], logical_table[row * width + col], selected);
            }
            output.push(selected);
        }
        selectors.extend(guarded);
    }
    Ok(EmbeddingViews {
        ids: ids.to_vec(),
        selectors,
        output,
        sequence: ids.len(),
        logical_vocabulary,
        width,
    })
}

/// Stable private row maxima. Equal values keep the first raw word, including
/// signed-zero ties; this deterministic tie rule is part of this CPU recipe.
pub fn row_max(
    g: &mut Graph,
    x: &[NodeId],
    rows: usize,
    cols: usize,
) -> Result<Vec<NodeId>, Error> {
    if x.len() != elements(rows, cols)? {
        return Err(Error::Shape("row maximum operand"));
    }
    nodes(g, x)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut maximum = x[row * cols];
        for col in 1..cols {
            let candidate = x[row * cols + col];
            let replace = g.less(maximum, candidate);
            maximum = g.select(replace, candidate, maximum);
        }
        out.push(maximum);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use ark_ff::One;

    // Keep native FP32 oracle rounding points visible to the compiler. FMA is
    // requested explicitly in its own helper, never obtained by contraction.
    #[inline(never)]
    fn add(a: f32, b: f32) -> f32 {
        std::hint::black_box(a) + std::hint::black_box(b)
    }
    #[inline(never)]
    fn mul(a: f32, b: f32) -> f32 {
        std::hint::black_box(a) * std::hint::black_box(b)
    }
    #[inline(never)]
    fn div(a: f32, b: f32) -> f32 {
        std::hint::black_box(a) / std::hint::black_box(b)
    }
    fn outputs(g: &Graph, input: &[u32]) -> Vec<u32> {
        let v = g.eval(input).unwrap();
        g.outputs.iter().map(|&i| v[i]).collect()
    }

    #[test]
    fn matmul_reduction_order_is_public_and_changes_rounding() {
        let input = [(-1f32).to_bits(), 0x3f80_0001, 1f32.to_bits(), 0x3f7f_fffe];
        let mut g = Graph::new(4);
        let a = matmul(
            &mut g,
            &[0, 1],
            &[2, 3],
            1,
            2,
            1,
            MatmulOrder::SeparateMulAdd,
        )
        .unwrap();
        let b = matmul(&mut g, &[0, 1], &[2, 3], 1, 2, 1, MatmulOrder::Fma).unwrap();
        g.outputs = [a, b].concat();
        let x = input.map(f32::from_bits);
        let separate = add(add(0.0, mul(x[0], x[2])), mul(x[1], x[3]));
        let fused = x[1].mul_add(x[3], x[0].mul_add(x[2], 0.0));
        assert_eq!(
            outputs(&g, &input),
            vec![separate.to_bits(), fused.to_bits()]
        );
        assert_ne!(separate.to_bits(), fused.to_bits());
        g.compile(&input).unwrap().circuit.check().unwrap();
    }

    #[test]
    fn rms_norm_uses_raw_nonunit_gains_and_the_declared_operation_order() {
        let input = [0.5f32, -0.25, 1.0, -2.0, 2.0, 0.5, -1.0, 1.25].map(f32::to_bits);
        let epsilon = 1e-5f32;
        let mut g = Graph::new(8);
        let v = rms_norm(
            &mut g,
            &[0, 1, 2, 3],
            &[4, 5, 6, 7],
            1,
            4,
            epsilon.to_bits(),
        )
        .unwrap();
        g.outputs = [v.output.clone(), v.normalized.clone(), v.inverse.clone()].concat();
        let x = input.map(f32::from_bits);
        let mut sum = 0f32;
        for &value in &x[..4] {
            sum = add(sum, mul(value, value));
        }
        let inverse = div(1.0, add(div(sum, 4.0), epsilon).sqrt());
        let normalized = x[..4]
            .iter()
            .map(|&value| mul(value, inverse))
            .collect::<Vec<_>>();
        let expected = normalized
            .iter()
            .zip(&x[4..])
            .map(|(&a, &b)| mul(a, b).to_bits())
            .chain(normalized.iter().map(|x| x.to_bits()))
            .chain([inverse.to_bits()])
            .collect::<Vec<_>>();
        assert_eq!(outputs(&g, &input), expected);
        let c = g.compile(&input).unwrap();
        c.circuit.check().unwrap();
        let mut bad = c.circuit.clone();
        bad.witness[c.output_words[0].raw] += B::one();
        assert!(bad.check().is_err());
    }

    #[test]
    fn embedding_preserves_signed_zero_and_repeated_ordered_indices() {
        // Three IDs, followed by a logical 4x2 table; ID words are uint bits.
        let input = [
            1,
            3,
            1,
            0,
            2f32.to_bits(),
            0x8000_0000,
            1,
            3f32.to_bits(),
            4f32.to_bits(),
            (-5f32).to_bits(),
            6f32.to_bits(),
        ];
        let mut g = Graph::new(input.len());
        let v = embedding(&mut g, &[0, 1, 2], &(3..11).collect::<Vec<_>>(), 4, 2).unwrap();
        assert_eq!(v.ids, vec![0, 1, 2]);
        g.outputs = v.output;
        assert_eq!(
            outputs(&g, &input),
            vec![
                0x8000_0000,
                1,
                (-5f32).to_bits(),
                6f32.to_bits(),
                0x8000_0000,
                1
            ]
        );
        g.compile(&input).unwrap().circuit.check().unwrap();
        let mut invalid = input;
        invalid[0] = 4; // would be a storage padding row, never a logical token.
        assert!(g.eval(&invalid).is_err());
        assert!(g.compile(&invalid).is_err());
        let sub = g.subgraph(&[g.outputs[0]]).unwrap();
        assert!(
            sub.graph
                .eval(&sub.project_inputs(&invalid).unwrap())
                .is_err()
        );
    }

    #[test]
    fn embedding_topology_is_independent_of_private_ids_and_table_values() {
        let mut g = Graph::new(5);
        let v = embedding(&mut g, &[0], &[1, 2, 3, 4], 4, 1).unwrap();
        g.outputs = v.output;
        let a = g
            .compile(&[
                0,
                0x8000_0000,
                2f32.to_bits(),
                3f32.to_bits(),
                4f32.to_bits(),
            ])
            .unwrap();
        let b = g
            .compile(&[
                3,
                5f32.to_bits(),
                6f32.to_bits(),
                7f32.to_bits(),
                8f32.to_bits(),
            ])
            .unwrap();
        a.circuit.check().unwrap();
        b.circuit.check().unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        assert_ne!(a.circuit.witness, b.circuit.witness);
        let mut bad = a.circuit.clone();
        bad.witness[a.output_words[0].raw] += B::one();
        assert!(bad.check().is_err());
    }

    #[test]
    fn rope_literal_pairing_and_rotation_order_are_explicit() {
        let input = [1.25f32, -2.5, 3.0, 4.0].map(f32::to_bits);
        let cos = [0.6f32.to_bits(), 1f32.to_bits()];
        let sin = [0.8f32.to_bits(), 0];
        for pairing in [RopePairing::Adjacent, RopePairing::SplitHalf] {
            let mut g = Graph::new(4);
            g.outputs = rope(&mut g, &[0, 1, 2, 3], 1, 4, &cos, &sin, pairing).unwrap();
            let mut expected = input;
            for k in 0..2 {
                let (a, b) = match pairing {
                    RopePairing::Adjacent => (2 * k, 2 * k + 1),
                    RopePairing::SplitHalf => (k, k + 2),
                };
                let (av, bv) = (f32::from_bits(input[a]), f32::from_bits(input[b]));
                let (c, s) = (f32::from_bits(cos[k]), f32::from_bits(sin[k]));
                expected[a] = add(mul(av, c), -mul(bv, s)).to_bits();
                expected[b] = add(mul(av, s), mul(bv, c)).to_bits();
            }
            assert_eq!(outputs(&g, &input), expected);
            g.compile(&input).unwrap().circuit.check().unwrap();
        }
    }

    #[test]
    fn row_max_keeps_the_first_word_on_equal_values_including_signed_zero() {
        let mut g = Graph::new(6);
        g.outputs = row_max(&mut g, &[0, 1, 2, 3, 4, 5], 2, 3).unwrap();
        let input = [
            0x8000_0000,
            0,
            (-1f32).to_bits(),
            (-3f32).to_bits(),
            2f32.to_bits(),
            2f32.to_bits(),
        ];
        assert_eq!(outputs(&g, &input), vec![0x8000_0000, 2f32.to_bits()]);
        g.compile(&input).unwrap().circuit.check().unwrap();
    }

    #[test]
    fn view_helpers_preserve_identity_and_bad_shapes_or_literals_fail() {
        assert_eq!(
            transpose(&[0, 1, 2, 3, 4, 5], 2, 3).unwrap(),
            vec![0, 3, 1, 4, 2, 5]
        );
        let mut g = Graph::new(2);
        assert!(matmul(&mut g, &[0], &[1], 1, 0, 1, MatmulOrder::Fma).is_err());
        assert!(rms_norm(&mut g, &[0], &[1], 1, 1, 0).is_err());
        assert!(rms_norm(&mut g, &[0], &[1], 1, 1, 0x7f80_0000).is_err());
        assert!(embedding(&mut g, &[0], &[1], 257, 1).is_err());
        assert!(rope(&mut g, &[0], 1, 1, &[], &[], RopePairing::Adjacent).is_err());
        assert!(residual_add(&mut g, &[0], &[2]).is_err());
        let out = residual_add(&mut g, &[0], &[1]).unwrap();
        g.outputs = out;
        assert_eq!(
            outputs(&g, &[0x3f80_0001, (-1f32).to_bits()]),
            vec![(2f32.powi(-23)).to_bits()]
        );
    }
}
