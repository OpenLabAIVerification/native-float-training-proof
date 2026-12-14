//! Declared IEEE binary32 backward over authenticated provisional forward leaves.
//!
//! Every Mul/Add/Sub/Div is a separate RNE operation; dots start at +0 and
//! accumulate in increasing contraction-index order, with NO fused MACs. Cast
//! adjoints are straight-through. This specifies a new backward recipe, not
//! stock PyTorch/GPU equivalence or an IEEE implementation of the forward pass.
use super::fp32_graph::{self, Graph, NodeId, Op};
use super::step_circuit as step;
use crate::adamw_ssa::native_numeric::decode_public_dyadic;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::wide;
use ark_ff::{PrimeField, Zero};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
pub const VERSION: &[u8] = b"PRIVATE-CPU-FP32-BACKWARD-NO-FMA-v1\0";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Fp8,
    ExactDyadic { frac: u32, bits: u32 },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSpec {
    pub name: String,
    pub len: usize,
    pub offset: usize,
    pub kind: SourceKind,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradientSpec {
    pub name: String,
    pub len: usize,
    pub offset: usize,
    pub nodes: Vec<NodeId>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub sources: Vec<SourceSpec>,
    pub gradients: Vec<GradientSpec>,
    pub graph: Graph,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Source(&'static str),
    Graph(fp32_graph::Error),
}
/// Witness-side conversion helper only. The outer construction must prove this
/// conversion and bind the field source to its actual forward commitment.
pub fn source_bits(kind: SourceKind, value: B) -> Result<u32, Error> {
    if let SourceKind::ExactDyadic { frac, bits } = kind {
        if bits == 0 || bits > 55 || frac > 149 {
            return Err(Error::Source("unapproved dyadic domain"));
        }
    }
    if value.is_zero() {
        return Ok(0);
    } // The FIELD forward has no negative zero.
    match kind {
        SourceKind::Fp8 => (0..256)
            .map(Fp8::from_bits)
            .find(|q| q.to_field::<B>() == value)
            .map(|q| (q.dequantize() as f32).to_bits())
            .ok_or(Error::Source("not a repository FP8 value")),
        SourceKind::ExactDyadic { frac, bits } => {
            if bits == 0 || bits > 55 || frac > 149 {
                return Err(Error::Source("unapproved dyadic domain"));
            }
            let (sign, magnitude) = wide::decompose_exact_dyadic(value, frac, bits)
                .ok_or(Error::Source("forward leaf outside fixed grid/bound"))?;
            let decoded = decode_public_dyadic(value.into_bigint().0[0], frac)
                .map_err(|_| Error::Source("dyadic FP32 conversion"))?;
            if decoded.negative != sign || decoded.magnitude != magnitude {
                return Err(Error::Source("noncanonical dyadic lift"));
            }
            Ok(decoded.fp32_bits)
        }
    }
}
impl Recipe {
    pub fn source(&self, name: &str) -> Option<&SourceSpec> {
        self.sources.iter().find(|s| s.name == name)
    }
    pub fn digest(&self) -> Result<[u8; 32], Error> {
        let mut h = Sha256::new();
        h.update(VERSION);
        h.update(self.graph.digest().map_err(Error::Graph)?);
        for s in &self.sources {
            h.update((s.name.len() as u64).to_le_bytes());
            h.update(s.name.as_bytes());
            h.update((s.offset as u64).to_le_bytes());
            h.update((s.len as u64).to_le_bytes());
            match s.kind {
                SourceKind::Fp8 => h.update([0]),
                SourceKind::ExactDyadic { frac, bits } => {
                    h.update([1]);
                    h.update(frac.to_le_bytes());
                    h.update(bits.to_le_bytes());
                }
            }
        }
        for g in &self.gradients {
            h.update((g.name.len() as u64).to_le_bytes());
            h.update(g.name.as_bytes());
            h.update((g.offset as u64).to_le_bytes());
            h.update((g.len as u64).to_le_bytes());
            for &node in &g.nodes {
                h.update((node as u64).to_le_bytes());
            }
        }
        Ok(h.finalize().into())
    }
    pub fn gradient_words(&self, inputs: &[u32]) -> Result<Vec<Vec<u32>>, Error> {
        let values = self.graph.eval(inputs).map_err(Error::Graph)?;
        Ok(self
            .gradients
            .iter()
            .map(|g| g.nodes.iter().map(|&n| values[n]).collect())
            .collect())
    }
}
struct Builder {
    graph: Graph,
    zero: NodeId,
    constants: BTreeMap<u32, NodeId>,
}
impl Builder {
    fn new(inputs: usize) -> Self {
        let mut graph = Graph::new(inputs);
        let zero = graph.constant(0);
        Self {
            graph,
            zero,
            constants: BTreeMap::from([(0, zero)]),
        }
    }
    fn constant(&mut self, value: f32) -> NodeId {
        let bits = value.to_bits();
        if let Some(&id) = self.constants.get(&bits) {
            return id;
        }
        let id = self.graph.constant(bits);
        self.constants.insert(bits, id);
        id
    }
    fn op(&mut self, op: Op, a: NodeId, b: NodeId) -> NodeId {
        self.graph.operation(op, a, Some(b), None)
    }
    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Add, a, b)
    }
    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Mul, a, b)
    }
    fn sum(&mut self, terms: impl IntoIterator<Item = NodeId>) -> NodeId {
        let mut out = self.zero;
        for term in terms {
            out = self.add(out, term);
        }
        out
    }
    fn mm(
        &mut self,
        a: &[NodeId],
        b: &[NodeId],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<NodeId> {
        let mut out = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                let mut acc = self.zero;
                for k in 0..inner {
                    let term = self.mul(a[i * inner + k], b[k * cols + j]);
                    acc = self.add(acc, term);
                }
                out.push(acc);
            }
        }
        out
    }
    fn add_vec(&mut self, a: &[NodeId], b: &[NodeId]) -> Vec<NodeId> {
        a.iter().zip(b).map(|(&a, &b)| self.add(a, b)).collect()
    }
    fn mul_vec(&mut self, a: &[NodeId], b: &[NodeId]) -> Vec<NodeId> {
        a.iter().zip(b).map(|(&a, &b)| self.mul(a, b)).collect()
    }
    fn norm(
        &mut self,
        x: &[NodeId],
        r: &[NodeId],
        gamma: &[NodeId],
        incoming: &[NodeId],
    ) -> (Vec<NodeId>, Vec<NodeId>) {
        let quarter = self.constant(0.25);
        let mut gx = vec![self.zero; 16];
        let mut gg = vec![self.zero; 4];
        for row in 0..4 {
            let mut eff = Vec::with_capacity(4);
            let mut terms = Vec::with_capacity(4);
            for d in 0..4 {
                let g = self.mul(incoming[row * 4 + d], gamma[d]);
                eff.push(g);
                terms.push(self.mul(g, x[row * 4 + d]));
            }
            let dot = self.sum(terms);
            let r2 = self.mul(r[row], r[row]);
            let r3 = self.mul(r2, r[row]);
            let c = self.mul(r3, dot);
            for d in 0..4 {
                let i = row * 4 + d;
                let first = self.mul(r[row], eff[d]);
                let second = self.mul(c, x[i]);
                let second = self.mul(second, quarter);
                gx[i] = self.op(Op::Sub, first, second);
                let base = self.mul(x[i], r[row]);
                let contribution = self.mul(incoming[i], base);
                gg[d] = self.add(gg[d], contribution);
            }
        }
        (gx, gg)
    }
    fn rope(&mut self, x: &[NodeId], cos: &[B], sin: &[B]) -> Result<Vec<NodeId>, Error> {
        let mut out = Vec::with_capacity(16);
        for j in 0..16 {
            let c = self.constant(f32::from_bits(source_bits(SourceKind::Fp8, cos[j])?));
            let s = self.constant(f32::from_bits(source_bits(SourceKind::Fp8, sin[j ^ 1])?));
            let a = self.mul(x[j], c);
            let b = self.mul(x[j ^ 1], s);
            out.push(self.add(a, b));
        }
        Ok(out)
    }
}
fn trans(a: &[NodeId], rows: usize, cols: usize) -> Vec<NodeId> {
    (0..a.len())
        .map(|i| a[(i % rows) * cols + i / rows])
        .collect()
}

/// Canonical 352-source/116-output graph. Source ranges are fixed metadata;
/// the token selectors MUST additionally be authenticated to the hidden IDs.
pub fn build(p: &step::Profile) -> Result<Recipe, Error> {
    p.validate().map_err(|_| Error::Profile)?;
    if !p.norms.iter().all(|n| n.trainable_gains)
        || p.loss.label_rule != super::token_binding_circuit::LabelRule::ShiftedNextToken
    {
        return Err(Error::Profile);
    }
    let mut sources = Vec::new();
    let mut offset = 0;
    let mut put = |name: String, len: usize, kind: SourceKind| {
        sources.push(SourceSpec {
            name,
            len,
            offset,
            kind,
        });
        offset += len;
    };
    for (i, (name, len)) in step::weight_names(p)
        .into_iter()
        .zip(step::weight_lengths(p))
        .enumerate()
    {
        put(
            format!("weight/{name}"),
            len,
            if i < 8 {
                // FP8 membership is authenticated by the forward proof. This
                // additional F9 bound restricts the development weights to |w|<4.
                SourceKind::ExactDyadic { frac: 9, bits: 11 }
            } else {
                SourceKind::ExactDyadic { frac: 20, bits: 22 }
            },
        );
    }
    for (index, name) in ["norm-attention", "norm-mlp", "norm-head"]
        .into_iter()
        .enumerate()
    {
        let n = &p.norms[index].params;
        if n.in_frac + 4 > 55 || n.r_frac + 6 > 55 || n.in_frac + n.r_frac + 32 > 55 {
            return Err(Error::Profile);
        }
        put(
            format!("{name}/x"),
            16,
            SourceKind::ExactDyadic {
                frac: n.in_frac,
                bits: n.in_frac + 4,
            },
        );
        put(
            format!("{name}/r"),
            4,
            SourceKind::ExactDyadic {
                frac: n.r_frac,
                bits: n.r_frac + 6,
            },
        );
        if index > 0 {
            let frac = n
                .in_frac
                .checked_add(n.r_frac)
                .and_then(|f| f.checked_add(20))
                .ok_or(Error::Profile)?;
            if frac + 12 > 55 {
                return Err(Error::Profile);
            }
            put(
                format!("{name}/y"),
                16,
                SourceKind::ExactDyadic {
                    frac,
                    bits: frac + 12,
                },
            );
        }
    }
    // The four-term exact FIELD contraction has numerator bound
    // y_bits + weight_bits + log2(4) <63, strictly below p/2 before reduction.
    let up_frac = p.norms[1].params.in_frac + p.norms[1].params.r_frac + 20 + 9;
    let up_y_bits = p.norms[1].params.in_frac + p.norms[1].params.r_frac + 20 + 12;
    if up_y_bits + 11 + 2 >= 63 {
        return Err(Error::Profile);
    }
    put(
        "mlp/up".into(),
        8,
        SourceKind::ExactDyadic {
            frac: up_frac,
            bits: 55,
        },
    );
    for name in ["mlp/silu", "mlp/silu-prime", "mlp/h-operand"] {
        put(name.into(), 8, SourceKind::Fp8);
    }
    for name in [
        "attention/operand",
        "attention/q",
        "attention/k",
        "attention/v",
    ] {
        put(name.into(), 16, SourceKind::Fp8);
    }
    put(
        "attention/p16".into(),
        16,
        SourceKind::ExactDyadic { frac: 16, bits: 17 },
    );
    put(
        "head/probabilities".into(),
        16,
        SourceKind::ExactDyadic { frac: 20, bits: 21 },
    );
    put(
        "tokens/selectors".into(),
        16,
        SourceKind::ExactDyadic { frac: 0, bits: 1 },
    );
    let nodes = sources
        .iter()
        .map(|s| {
            (
                s.name.clone(),
                (s.offset..s.offset + s.len).collect::<Vec<_>>(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let s = |name: &str| nodes.get(name).unwrap().clone();
    let mut b = Builder::new(offset);
    let embedding = s("weight/embedding");
    let wq = s("weight/wq");
    let wo = s("weight/wo");
    let wk = s("weight/wk");
    let wv = s("weight/wv");
    let wg = s("weight/wgate");
    let wu = s("weight/wup");
    let wd = s("weight/wdown");
    let probabilities = s("head/probabilities");
    let selectors = s("tokens/selectors");
    let third = b.constant(3.0);
    let mut delta = vec![b.zero; 16];
    for i in 0..3 {
        for v in 0..4 {
            let residual = b.op(
                Op::Sub,
                probabilities[i * 4 + v],
                selectors[(i + 1) * 4 + v],
            );
            delta[i * 4 + v] = b.op(Op::Div, residual, third);
        }
    }
    let grad_nf = b.mm(&delta, &embedding, 4, 4, 4);
    let nf = s("norm-head/y");
    let grad_head = b.mm(&trans(&nf, 4, 4), &delta, 4, 4, 4);
    let (grad_x3, gg3) = b.norm(
        &s("norm-head/x"),
        &s("norm-head/r"),
        &s("weight/norm-head-gain"),
        &grad_nf,
    );
    let grad_h = b.mm(&grad_x3, &trans(&wd, 2, 4), 4, 4, 2);
    let grad_silu = b.mul_vec(&grad_h, &s("mlp/up"));
    let grad_up = b.mul_vec(&grad_h, &s("mlp/silu"));
    let grad_gate = b.mul_vec(&grad_silu, &s("mlp/silu-prime"));
    let n2 = s("norm-mlp/y");
    let grad_wgate = b.mm(&trans(&n2, 4, 4), &grad_gate, 4, 4, 2);
    let grad_wup = b.mm(&trans(&n2, 4, 4), &grad_up, 4, 4, 2);
    let grad_wdown = b.mm(&trans(&s("mlp/h-operand"), 4, 2), &grad_x3, 2, 4, 4);
    let ng = b.mm(&grad_gate, &trans(&wg, 4, 2), 4, 2, 4);
    let nu = b.mm(&grad_up, &trans(&wu, 4, 2), 4, 2, 4);
    let grad_n2 = b.add_vec(&ng, &nu);
    let (grad_xc, gg2) = b.norm(
        &s("norm-mlp/x"),
        &s("norm-mlp/r"),
        &s("weight/norm-mlp-gain"),
        &grad_n2,
    );
    let grad_x2 = b.add_vec(&grad_x3, &grad_xc);
    let q = s("attention/q");
    let k = s("attention/k");
    let v = s("attention/v");
    let probability = s("attention/p16");
    let grad_av = b.mm(&grad_x2, &trans(&wo, 4, 4), 4, 4, 4);
    let grad_p = b.mm(&grad_av, &trans(&v, 4, 4), 4, 4, 4);
    let grad_v = b.mm(&trans(&probability, 4, 4), &grad_av, 4, 4, 4);
    let half = b.constant(0.5);
    let mut grad_scores = vec![b.zero; 16];
    for row in 0..4 {
        let terms = (0..4)
            .map(|j| b.mul(probability[row * 4 + j], grad_p[row * 4 + j]))
            .collect::<Vec<_>>();
        let dot = b.sum(terms);
        for j in 0..4 {
            let diff = b.op(Op::Sub, grad_p[row * 4 + j], dot);
            let value = b.mul(probability[row * 4 + j], diff);
            grad_scores[row * 4 + j] = b.mul(value, half);
        }
    }
    let grq = b.mm(&grad_scores, &k, 4, 4, 4);
    let grk = b.mm(&trans(&grad_scores, 4, 4), &q, 4, 4, 4);
    let (cos, sin) = p.attention.rope.tables::<B>();
    let grad_q = b.rope(&grq, &cos.evals, &sin.evals)?;
    let grad_k = b.rope(&grk, &cos.evals, &sin.evals)?;
    let operand = s("attention/operand");
    let grad_wq = b.mm(&trans(&operand, 4, 4), &grad_q, 4, 4, 4);
    let grad_wk = b.mm(&trans(&operand, 4, 4), &grad_k, 4, 4, 4);
    let grad_wv = b.mm(&trans(&operand, 4, 4), &grad_v, 4, 4, 4);
    let normalized_av = b.mm(&probability, &v, 4, 4, 4);
    let grad_wo = b.mm(&trans(&normalized_av, 4, 4), &grad_x2, 4, 4, 4);
    let gq = b.mm(&grad_q, &trans(&wq, 4, 4), 4, 4, 4);
    let gk = b.mm(&grad_k, &trans(&wk, 4, 4), 4, 4, 4);
    let gv = b.mm(&grad_v, &trans(&wv, 4, 4), 4, 4, 4);
    let sum = b.add_vec(&gq, &gk);
    let grad_n1 = b.add_vec(&sum, &gv);
    let (grad_norm_x0, gg1) = b.norm(
        &s("norm-attention/x"),
        &s("norm-attention/r"),
        &s("weight/norm-attention-gain"),
        &grad_n1,
    );
    let grad_x0 = b.add_vec(&grad_x2, &grad_norm_x0);
    let mut tied = vec![b.zero; 16];
    for token in 0..4 {
        for d in 0..4 {
            let contributions = (0..4)
                .map(|i| b.mul(selectors[i * 4 + token], grad_x0[i * 4 + d]))
                .collect::<Vec<_>>();
            let scatter = b.sum(contributions);
            tied[token * 4 + d] = b.add(scatter, grad_head[d * 4 + token]);
        }
    }
    let gradient_values = [
        tied, grad_wq, grad_wo, grad_wk, grad_wv, grad_wgate, grad_wup, grad_wdown, gg1, gg2, gg3,
    ];
    let mut gradients = Vec::new();
    let mut offset = 0;
    for (name, nodes) in step::weight_names(p).into_iter().zip(gradient_values) {
        let len = nodes.len();
        gradients.push(GradientSpec {
            name,
            len,
            offset,
            nodes: nodes.clone(),
        });
        offset += len;
        b.graph.outputs.extend(nodes);
    }
    b.graph.validate().map_err(Error::Graph)?;
    Ok(Recipe {
        sources,
        gradients,
        graph: b.graph,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{
        attention_circuit as a, head_probability_circuit as hp, loss_circuit as loss,
        mlp_circuit as m, norm_circuit as n, token_binding_circuit::LabelRule,
    };
    use super::*;
    fn profile() -> step::Profile {
        step::Profile {
            attention: a::Profile {
                sequence: 4,
                features: 4,
                n1_frac: 10,
                rope_out_frac: 21,
                v_pre_frac: 12,
                requant_frac: 13,
                attn_frac: 20,
                head_domain: true,
                rope: crate::rope::RopeConfig::llama(2, 2, 0),
            },
            mlp: m::Profile {
                sequence: 4,
                width: 4,
                ff: 2,
                private_h_scales: true,
                gate_frac: 20,
                h_frac: 25,
                h_operand_frac: 0,
                h_block: 8,
                h_block_fracs: vec![],
                x2_frac: 10,
                out_frac: 4,
                out_shift: 0,
                x3_frac: 12,
            },
            norms: std::array::from_fn(|i| n::Profile {
                rows: 4,
                trainable_gains: true,
                params: crate::stark::norm::RmsNormParams {
                    n_col: 2,
                    in_frac: [4, 10, 10][i],
                    r_frac: [6, 6, 7][i],
                    eps_magnitude: 1,
                    accuracy_bits: 8,
                },
            }),
            probability: hp::Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: crate::wide_exp::WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 21,
                    out_frac_bits: 30,
                },
            },
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule: LabelRule::ShiftedNextToken,
            },
        }
    }
    // Independent native-f32 loop reference. Each helper is a rounding barrier;
    // no mul_add, finite-field arithmetic, graph evaluation or numerical-gadget
    // implementation is used by this reference computation.
    #[inline(never)]
    fn round(x: f32) -> f32 {
        f32::from_bits(std::hint::black_box(x.to_bits()))
    }
    fn plus(a: f32, b: f32) -> f32 {
        round(a + b)
    }
    fn times(a: f32, b: f32) -> f32 {
        round(a * b)
    }
    fn minus(a: f32, b: f32) -> f32 {
        round(a - b)
    }
    fn divide(a: f32, b: f32) -> f32 {
        round(a / b)
    }
    fn mat(a: &[f32], b: &[f32], r: usize, k: usize, c: usize) -> Vec<f32> {
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            for j in 0..c {
                for q in 0..k {
                    out[i * c + j] = plus(out[i * c + j], times(a[i * k + q], b[q * c + j]));
                }
            }
        }
        out
    }
    fn transpose(a: &[f32], r: usize, c: usize) -> Vec<f32> {
        let mut out = vec![0.0; a.len()];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = a[i * c + j];
            }
        }
        out
    }
    fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(&a, &b)| plus(a, b)).collect()
    }
    fn mul(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(&a, &b)| times(a, b)).collect()
    }
    fn norm(x: &[f32], r: &[f32], gamma: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut gx = vec![0.0; 16];
        let mut gg = vec![0.0; 4];
        for row in 0..4 {
            let effective = (0..4)
                .map(|d| times(g[row * 4 + d], gamma[d]))
                .collect::<Vec<_>>();
            let mut dot = 0.0;
            for d in 0..4 {
                dot = plus(dot, times(effective[d], x[row * 4 + d]));
            }
            let r2 = times(r[row], r[row]);
            let r3 = times(r2, r[row]);
            let c = times(r3, dot);
            for d in 0..4 {
                let i = row * 4 + d;
                gx[i] = minus(times(r[row], effective[d]), times(times(c, x[i]), 0.25));
                gg[d] = plus(gg[d], times(g[i], times(x[i], r[row])));
            }
        }
        (gx, gg)
    }
    fn reference(p: &step::Profile, leaves: &BTreeMap<String, Vec<f32>>) -> Vec<Vec<u32>> {
        let s = |name: &str| leaves.get(name).unwrap().clone();
        let emb = s("weight/embedding");
        let selectors = s("tokens/selectors");
        let prob = s("head/probabilities");
        let mut delta = vec![0.0; 16];
        for i in 0..3 {
            for v in 0..4 {
                delta[i * 4 + v] = divide(minus(prob[i * 4 + v], selectors[(i + 1) * 4 + v]), 3.0);
            }
        }
        let gnf = mat(&delta, &emb, 4, 4, 4);
        let gh = mat(&transpose(&s("norm-head/y"), 4, 4), &delta, 4, 4, 4);
        let (gx3, gg3) = norm(
            &s("norm-head/x"),
            &s("norm-head/r"),
            &s("weight/norm-head-gain"),
            &gnf,
        );
        let g_h = mat(&gx3, &transpose(&s("weight/wdown"), 2, 4), 4, 4, 2);
        let gs = mul(&g_h, &s("mlp/up"));
        let gu = mul(&g_h, &s("mlp/silu"));
        let ggate = mul(&gs, &s("mlp/silu-prime"));
        let n2 = s("norm-mlp/y");
        let gwg = mat(&transpose(&n2, 4, 4), &ggate, 4, 4, 2);
        let gwu = mat(&transpose(&n2, 4, 4), &gu, 4, 4, 2);
        let gwd = mat(&transpose(&s("mlp/h-operand"), 4, 2), &gx3, 2, 4, 4);
        let gn2 = add(
            &mat(&ggate, &transpose(&s("weight/wgate"), 4, 2), 4, 2, 4),
            &mat(&gu, &transpose(&s("weight/wup"), 4, 2), 4, 2, 4),
        );
        let (gxc, gg2) = norm(
            &s("norm-mlp/x"),
            &s("norm-mlp/r"),
            &s("weight/norm-mlp-gain"),
            &gn2,
        );
        let gx2 = add(&gx3, &gxc);
        let (q, k, v, p16) = (
            s("attention/q"),
            s("attention/k"),
            s("attention/v"),
            s("attention/p16"),
        );
        let gav = mat(&gx2, &transpose(&s("weight/wo"), 4, 4), 4, 4, 4);
        let gp = mat(&gav, &transpose(&v, 4, 4), 4, 4, 4);
        let gv = mat(&transpose(&p16, 4, 4), &gav, 4, 4, 4);
        let mut gscore = vec![0.0; 16];
        for row in 0..4 {
            let mut dot = 0.0;
            for j in 0..4 {
                dot = plus(dot, times(p16[row * 4 + j], gp[row * 4 + j]));
            }
            for j in 0..4 {
                gscore[row * 4 + j] =
                    times(times(p16[row * 4 + j], minus(gp[row * 4 + j], dot)), 0.5);
            }
        }
        let gqr = mat(&gscore, &k, 4, 4, 4);
        let gkr = mat(&transpose(&gscore, 4, 4), &q, 4, 4, 4);
        let (cos, sin) = p.attention.rope.tables::<B>();
        let rot = |x: &[f32]| {
            (0..16)
                .map(|j| {
                    plus(
                        times(
                            x[j],
                            f32::from_bits(source_bits(SourceKind::Fp8, cos.evals[j]).unwrap()),
                        ),
                        times(
                            x[j ^ 1],
                            f32::from_bits(source_bits(SourceKind::Fp8, sin.evals[j ^ 1]).unwrap()),
                        ),
                    )
                })
                .collect::<Vec<_>>()
        };
        let gq = rot(&gqr);
        let gk = rot(&gkr);
        let nt = transpose(&s("attention/operand"), 4, 4);
        let gwq = mat(&nt, &gq, 4, 4, 4);
        let gwk = mat(&nt, &gk, 4, 4, 4);
        let gwv = mat(&nt, &gv, 4, 4, 4);
        let gwo = mat(&transpose(&mat(&p16, &v, 4, 4, 4), 4, 4), &gx2, 4, 4, 4);
        let gn1 = add(
            &add(
                &mat(&gq, &transpose(&s("weight/wq"), 4, 4), 4, 4, 4),
                &mat(&gk, &transpose(&s("weight/wk"), 4, 4), 4, 4, 4),
            ),
            &mat(&gv, &transpose(&s("weight/wv"), 4, 4), 4, 4, 4),
        );
        let (gnx0, gg1) = norm(
            &s("norm-attention/x"),
            &s("norm-attention/r"),
            &s("weight/norm-attention-gain"),
            &gn1,
        );
        let gx0 = add(&gx2, &gnx0);
        let mut tied = vec![0.0; 16];
        for id in 0..4 {
            for d in 0..4 {
                let mut scatter = 0.0;
                for row in 0..4 {
                    scatter = plus(scatter, times(selectors[row * 4 + id], gx0[row * 4 + d]));
                }
                tied[id * 4 + d] = plus(scatter, gh[d * 4 + id]);
            }
        }
        [tied, gwq, gwo, gwk, gwv, gwg, gwu, gwd, gg1, gg2, gg3]
            .into_iter()
            .map(|v| v.into_iter().map(f32::to_bits).collect())
            .collect()
    }
    #[test]
    fn all_116_gradients_match_independent_per_operation_f32_loops() {
        let p = profile();
        let recipe = build(&p).unwrap();
        assert_eq!(recipe.graph.input_len, 352);
        assert_eq!(recipe.graph.outputs.len(), 116);
        assert_eq!(recipe.gradients.len(), 11);
        let mut leaves = BTreeMap::new();
        let mut input = vec![0; recipe.graph.input_len];
        for spec in &recipe.sources {
            let mut values = (0..spec.len)
                .map(|i| ((i % 3 + 1) as f32) * 0.125)
                .collect::<Vec<_>>();
            if spec.name.starts_with("weight/norm-") {
                values = vec![1.5, -0.5, 1.0, 2.0];
            }
            if spec.name.ends_with("/r") {
                values = vec![0.5, 1.0, 0.75, 0.5];
            }
            if spec.name == "head/probabilities" {
                values = vec![0.25; 16];
            }
            if spec.name == "attention/p16" {
                values = vec![
                    1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.25, 0.25, 0.5, 0.0, 0.25, 0.25, 0.25,
                    0.25,
                ];
            }
            if spec.name == "tokens/selectors" {
                values = vec![0.0; 16];
                for (row, id) in [1, 1, 3, 1].into_iter().enumerate() {
                    values[row * 4 + id] = 1.0;
                }
            }
            for (i, x) in values.iter().enumerate() {
                input[spec.offset + i] = x.to_bits();
            }
            leaves.insert(spec.name.clone(), values);
        }
        assert_eq!(
            recipe.gradient_words(&input).unwrap(),
            reference(&p, &leaves)
        );
        assert!(
            recipe
                .graph
                .nodes
                .iter()
                .all(|n| !matches!(n, fp32_graph::Node::Operation { op: Op::Fma, .. }))
        );
    }
    #[test]
    fn dots_round_each_add_instead_of_only_rounding_the_final_exact_sum() {
        let mut b = Builder::new(6);
        let out = b.mm(&[0, 1, 2], &[3, 4, 5], 1, 3, 1);
        b.graph.outputs = out;
        let values = b
            .graph
            .eval(&[
                16777216.0f32.to_bits(),
                1.0f32.to_bits(),
                (-16777216.0f32).to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ])
            .unwrap();
        assert_eq!(values[b.graph.outputs[0]], 0.0f32.to_bits()); // Exact sum would be1.
    }
    #[test]
    fn source_lifts_are_bounded_and_recipe_digest_binds_source_meanings() {
        assert_eq!(source_bits(SourceKind::Fp8, B::zero()).unwrap(), 0);
        assert!(source_bits(SourceKind::ExactDyadic { frac: 0, bits: 56 }, B::zero()).is_err());
        assert!(source_bits(SourceKind::ExactDyadic { frac: 9, bits: 11 }, B::from(4u64)).is_err());
        let recipe = build(&profile()).unwrap();
        let digest = recipe.digest().unwrap();
        let mut changed = recipe.clone();
        changed.sources[0].kind = SourceKind::ExactDyadic { frac: 9, bits: 12 };
        assert_ne!(digest, changed.digest().unwrap());
        let mut changed = recipe.clone();
        changed.gradients.swap(0, 1);
        assert_ne!(digest, changed.digest().unwrap());
        let mut changed = profile();
        changed.norms[1].params.in_frac = 12;
        assert!(build(&changed).is_err());
    }
}
