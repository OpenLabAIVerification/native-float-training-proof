//! S8 RoPE for eight public positions and one width-eight head.
//! Public BF16 tables were freshly generated from the pinned Levanter public
//! theta10000/factor1 position calculation. PUBLIC_ROPE.json records its source
//! hash and words; all128words match both frozen trace captures. No private
//! activation enters this table derivation. This is numerical correspondence
//! evidence, not a universal native compiler refinement theorem.
//! Separate BF16 products/sums and padded VJP signed-zero additions are kept.
use crate::private_training::fp32_graph::{Error, Graph, NodeId, Op};
use std::collections::HashMap;

pub const WORDS: usize = 64;
pub const ROWS: usize = 8;
pub const WIDTH: usize = 8;
pub const QUERY_SCALE_BITS: u32 = 0x3eb5_0000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forward {
    pub q_input_bf16: Vec<NodeId>,
    pub k_input_bf16: Vec<NodeId>,
    pub q_rot_bf16: Vec<NodeId>,
    pub q_rot_scaled: Vec<NodeId>,
    pub k_rot: Vec<NodeId>,
    sine: [NodeId; WORDS],
    cosine: [NodeId; WORDS],
}
impl Forward {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.q_input_bf16
            .iter()
            .chain(&self.k_input_bf16)
            .chain(&self.q_rot_bf16)
            .chain(&self.q_rot_scaled)
            .chain(&self.k_rot)
            .copied()
            .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Backward {
    pub q_scaled_grad_bf16: Vec<NodeId>,
    pub k_grad_bf16: Vec<NodeId>,
    pub dq32: Vec<NodeId>,
    pub dk32: Vec<NodeId>,
    /// Same native final add BEFORE its BF16 copy.
    pub dq_fp32: Vec<NodeId>,
    pub dk_fp32: Vec<NodeId>,
}
impl Backward {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.q_scaled_grad_bf16
            .iter()
            .chain(&self.k_grad_bf16)
            .chain(&self.dq32)
            .chain(&self.dk32)
            .copied()
            .collect()
    }
}
struct Native<'a> {
    graph: &'a mut Graph,
    flushed: HashMap<NodeId, NodeId>,
}
impl Native<'_> {
    fn flush(&mut self, word: NodeId) -> NodeId {
        if let Some(&id) = self.flushed.get(&word) {
            return id;
        }
        let id = self.graph.flush(word);
        self.flushed.insert(word, id);
        self.flushed.insert(id, id);
        id
    }
    fn op(&mut self, op: Op, a: NodeId, b: NodeId) -> NodeId {
        let a = self.flush(a);
        let b = self.flush(b);
        let id = self.graph.native_operation_simplified(op, a, Some(b), None);
        self.flush(id)
    }
    fn rounded_mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let id = self.op(Op::Mul, a, b);
        self.graph.bf16_cast(id)
    }
    fn rounded_add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let id = self.op(Op::Add, a, b);
        self.graph.bf16_cast(id)
    }
    fn neg_copy(&mut self, a: NodeId) -> NodeId {
        // Multiplication by -1 is an exact finite sign flip. No FTZ here:
        // native FNEG is a bit operation, including on signed subnormals.
        let minus_one = self.graph.constant(0xbf80_0000);
        let id = self
            .graph
            .operation_simplified(Op::Mul, a, Some(minus_one), None);
        self.graph.bf16_cast(id)
    }
}
fn validate(graph: &Graph, a: &[NodeId], b: &[NodeId]) -> Result<(), Error> {
    if a.len() != WORDS || b.len() != WORDS || a.iter().chain(b).any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native RoPE input shape or node"));
    }
    Ok(())
}
fn rotate_forward(
    n: &mut Native<'_>,
    x: &[NodeId],
    s: &[NodeId; WORDS],
    c: &[NodeId; WORDS],
) -> Vec<NodeId> {
    let mut out = Vec::with_capacity(WORDS);
    for row in 0..ROWS {
        for feature in 0..WIDTH {
            let i = row * WIDTH + feature;
            let cosine = n.rounded_mul(x[i], c[i]);
            let other = row * WIDTH + (feature + 4) % WIDTH;
            let rotated = if feature < 4 {
                n.neg_copy(x[other])
            } else {
                x[other]
            };
            let sine = n.rounded_mul(rotated, s[i]);
            out.push(n.rounded_add(cosine, sine));
        }
    }
    out
}
/// Inputs are the linear projections' already dequantized BF16-expanded
/// 8x8 outputs. The additional BF16 copies are idempotent at that boundary.
/// Native Q/K fused kernels first cast the FP32 dot, multiply the BF16 scale,
/// and cast again; those operations belong to the linear projection helper.
pub fn append_forward(graph: &mut Graph, q32: &[NodeId], k32: &[NodeId]) -> Result<Forward, Error> {
    validate(graph, q32, k32)?;
    let q_input_bf16: Vec<_> = q32.iter().map(|&id| graph.bf16_cast(id)).collect();
    let k_input_bf16: Vec<_> = k32.iter().map(|&id| graph.bf16_cast(id)).collect();
    let sine = SINE_BF16.map(|raw| graph.constant(raw));
    let cosine = COSINE_BF16.map(|raw| graph.constant(raw));
    let scale = graph.constant(QUERY_SCALE_BITS);
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    let q_rot_bf16 = rotate_forward(&mut n, &q_input_bf16, &sine, &cosine);
    let q_rot_scaled = q_rot_bf16
        .iter()
        .map(|&id| n.rounded_mul(id, scale))
        .collect();
    let k_rot = rotate_forward(&mut n, &k_input_bf16, &sine, &cosine);
    Ok(Forward {
        q_input_bf16,
        k_input_bf16,
        q_rot_bf16,
        q_rot_scaled,
        k_rot,
        sine,
        cosine,
    })
}
fn rotate_backward(
    n: &mut Native<'_>,
    grad: &[NodeId],
    s: &[NodeId; WORDS],
    c: &[NodeId; WORDS],
) -> (Vec<NodeId>, Vec<NodeId>) {
    let sine: Vec<_> = grad
        .iter()
        .zip(s)
        .map(|(&g, &s)| n.rounded_mul(g, s))
        .collect();
    let zero = n.graph.constant(0);
    let mut out = Vec::with_capacity(WORDS);
    let mut raw = Vec::with_capacity(WORDS);
    for row in 0..ROWS {
        for feature in 0..WIDTH {
            let i = row * WIDTH + feature;
            let other = row * WIDTH + (feature + 4) % WIDTH;
            let padded = if feature < 4 {
                n.rounded_add(zero, sine[other])
            } else {
                let negative = n.neg_copy(sine[other]);
                n.rounded_add(negative, zero)
            };
            let cosine = n.rounded_mul(grad[i], c[i]);
            let full = n.op(Op::Add, padded, cosine);
            raw.push(full);
            out.push(n.graph.bf16_cast(full));
        }
    }
    (out, raw)
}
/// Inputs are the raw FP32 attention-dot cotangents in token/head order.
/// Native Q first rounds the dot cotangent to BF16, multiplies/rounds the query
/// scale, then applies the inverse rotation. K only rounds before rotation.
/// Outputs are BF16-expanded cotangents before the linear projection VJPs.
pub fn append_backward(
    graph: &mut Graph,
    forward: &Forward,
    grad_q32: &[NodeId],
    grad_k32: &[NodeId],
) -> Result<Backward, Error> {
    validate(graph, grad_q32, grad_k32)?;
    if forward
        .ordered()
        .iter()
        .chain(&forward.sine)
        .chain(&forward.cosine)
        .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native RoPE forward node"));
    }
    let q_grad: Vec<_> = grad_q32.iter().map(|&id| graph.bf16_cast(id)).collect();
    let k_grad_bf16: Vec<_> = grad_k32.iter().map(|&id| graph.bf16_cast(id)).collect();
    let scale = graph.constant(QUERY_SCALE_BITS);
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    let q_scaled_grad_bf16: Vec<_> = q_grad.iter().map(|&id| n.rounded_mul(id, scale)).collect();
    let (dq32, dq_fp32) =
        rotate_backward(&mut n, &q_scaled_grad_bf16, &forward.sine, &forward.cosine);
    let (dk32, dk_fp32) = rotate_backward(&mut n, &k_grad_bf16, &forward.sine, &forward.cosine);
    Ok(Backward {
        q_scaled_grad_bf16,
        k_grad_bf16,
        dq32,
        dk32,
        dq_fp32,
        dk_fp32,
    })
}

pub const SINE_BF16: [u32; WORDS] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x3f570000, 0x3dcc0000, 0x3c240000, 0x3a830000, 0x3f570000, 0x3dcc0000, 0x3c240000, 0x3a830000,
    0x3f690000, 0x3e4b0000, 0x3ca40000, 0x3b030000, 0x3f690000, 0x3e4b0000, 0x3ca40000, 0x3b030000,
    0x3e110000, 0x3e970000, 0x3cf60000, 0x3b450000, 0x3e110000, 0x3e970000, 0x3cf60000, 0x3b450000,
    0xbf420000, 0x3ec70000, 0x3d240000, 0x3b830000, 0xbf420000, 0x3ec70000, 0x3d240000, 0x3b830000,
    0xbf750000, 0x3ef50000, 0x3d4d0000, 0x3ba40000, 0xbf750000, 0x3ef50000, 0x3d4d0000, 0x3ba40000,
    0xbe8f0000, 0x3f110000, 0x3d760000, 0x3bc50000, 0xbe8f0000, 0x3f110000, 0x3d760000, 0x3bc50000,
    0x3f280000, 0x3f250000, 0x3d8f0000, 0x3be50000, 0x3f280000, 0x3f250000, 0x3d8f0000, 0x3be50000,
];
pub const COSINE_BF16: [u32; WORDS] = [
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
    0x3f0a0000, 0x3f7f0000, 0x3f800000, 0x3f800000, 0x3f0a0000, 0x3f7f0000, 0x3f800000, 0x3f800000,
    0xbed50000, 0x3f7b0000, 0x3f800000, 0x3f800000, 0xbed50000, 0x3f7b0000, 0x3f800000, 0x3f800000,
    0xbf7d0000, 0x3f750000, 0x3f800000, 0x3f800000, 0xbf7d0000, 0x3f750000, 0x3f800000, 0x3f800000,
    0xbf270000, 0x3f6c0000, 0x3f800000, 0x3f800000, 0xbf270000, 0x3f6c0000, 0x3f800000, 0x3f800000,
    0x3e910000, 0x3f610000, 0x3f800000, 0x3f800000, 0x3e910000, 0x3f610000, 0x3f800000, 0x3f800000,
    0x3f760000, 0x3f530000, 0x3f800000, 0x3f800000, 0x3f760000, 0x3f530000, 0x3f800000, 0x3f800000,
    0x3f410000, 0x3f440000, 0x3f7f0000, 0x3f800000, 0x3f410000, 0x3f440000, 0x3f7f0000, 0x3f800000,
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_four_public_position_tables_are_unchanged() {
        assert_eq!(
            &SINE_BF16[..32],
            &crate::private_training::tiny_transformer_rope_graph::SINE_BF16
        );
        assert_eq!(
            &COSINE_BF16[..32],
            &crate::private_training::tiny_transformer_rope_graph::COSINE_BF16
        );
    }
    #[test]
    fn position_zero_is_identity_and_sign_copy_is_preserved() {
        let mut g = Graph::new(128);
        let f = append_forward(
            &mut g,
            &(0..64).collect::<Vec<_>>(),
            &(64..128).collect::<Vec<_>>(),
        )
        .unwrap();
        g.outputs = f.q_rot_bf16.iter().chain(&f.k_rot).copied().collect();
        let mut x = vec![1f32.to_bits(); 128];
        x[0] = 0x80000000;
        x[64] = 0x80000000;
        let v = g.eval(&x).unwrap();
        // Both original separate +0/-0 products and the final add participate.
        assert_eq!(v[f.q_rot_bf16[0]], 0x80000000);
        assert_eq!(v[f.k_rot[0]], 0x80000000);
        for j in 1..8 {
            assert_eq!(v[f.q_rot_bf16[j]], x[j]);
            assert_eq!(v[f.k_rot[j]], x[j + 64]);
        }
    }
}
