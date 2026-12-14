//! Verifier-owned connections to the fixed structural trace plan. This module
//! constructs numerical test cases, not a proof or an alternate acceptance
//! inventory. Trace words are private inputs; only mismatch COUNTS are returned.
use super::{mlp, norm, rope, PROFILE};
use crate::private_training::{
    deepseek_trace_binding as binding,
    fp32_graph::{Graph, NodeId},
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
pub const PLAN: &str = "d3c28f48c36fcd80c25c6e784587a330ff583e42a874e8dab76da856998b414d";
pub const LAYOUT_SHA256: &str = "8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6";
const F: &str = "root/e0079:scan/iter0000/";
const B: &str = "root/e0148:scan/iter0000/e0000:remat2/body/";
#[derive(Clone, Debug)]
pub struct Cell {
    pub semantic_id: String,
    pub element: usize,
    pub trace_index: usize,
}
#[derive(Clone, Debug)]
pub struct Claim {
    pub node: NodeId,
    pub cell: Cell,
}
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub graph: Graph,
    pub inputs: Vec<Cell>,
    pub claims: Vec<Claim>,
}
#[derive(Clone, Debug)]
pub struct Report {
    pub name: String,
    pub input_words: usize,
    pub checked_words: usize,
    pub mismatches: usize,
    pub graph_nodes: usize,
    pub graph_sha256: String,
}
impl Report {
    pub fn to_json(&self) -> Value {
        json!({"component":self.name,"input_words":self.input_words,"checked_words":self.checked_words,"mismatches":self.mismatches,"graph_nodes":self.graph_nodes,"graph_sha256":self.graph_sha256})
    }
}
impl Case {
    /// Context controls are public valid zeros, NEVER captured secret inputs.
    pub fn public_control_inputs(&self) -> Vec<u32> {
        vec![0; self.graph.input_len]
    }

    pub fn check(&self, words: &[u32]) -> Result<Report, String> {
        let input = self
            .inputs
            .iter()
            .map(|c| {
                words
                    .get(c.trace_index)
                    .copied()
                    .ok_or("trace input index".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let values = self
            .graph
            .eval(&input)
            .map_err(|_| format!("{} graph evaluation refused", self.name))?;
        let mut mismatches = 0;
        for claim in &self.claims {
            if values[claim.node]
                != *words
                    .get(claim.cell.trace_index)
                    .ok_or("trace output index")?
            {
                mismatches += 1;
            }
        }
        Ok(Report {
            name: self.name.clone(),
            input_words: input.len(),
            checked_words: self.claims.len(),
            mismatches,
            graph_nodes: self.graph.nodes.len(),
            graph_sha256: self
                .graph
                .digest()
                .map_err(|_| "graph digest")?
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
        })
    }
    /// Public selectors for an externally rebuilt coordinator statement. Root,
    /// page prefix, view tree and accepted event inventory remain caller-owned.
    pub fn selector_payload(&self) -> Value {
        json!({"schema":"deepseek-s8-native-selectors-v1","profile_id":PROFILE,"plan_sha256":PLAN,"component":self.name,"inputs":self.inputs.iter().enumerate().map(|(n,c)|json!({"node":n,"semantic_id":c.semantic_id,"element":c.element,"trace_index":c.trace_index})).collect::<Vec<_>>(),"outputs":self.claims.iter().map(|c|json!({"node":c.node,"semantic_id":c.cell.semantic_id,"element":c.cell.element,"trace_index":c.cell.trace_index})).collect::<Vec<_>>()})
    }
}
struct Layout {
    entries: BTreeMap<String, binding::Entry>,
}
impl Layout {
    fn new(layout: &Value) -> Result<Self, String> {
        if binding::sha(&binding::canonical(layout)?) != LAYOUT_SHA256 {
            return Err("S8 native approved layout digest".into());
        }
        if layout["plan_sha256"] != PLAN {
            return Err("S8 native component requires approved frozen structural plan".into());
        }
        let (es, total) = binding::entries(layout)?;
        if es.len() != 1949 || total != 152646 {
            return Err("S8 native trace census".into());
        }
        let entries = layout["entries"]
            .as_array()
            .unwrap()
            .iter()
            .zip(es)
            .map(|(v, e)| (v["semantic_id"].as_str().unwrap().to_owned(), e))
            .collect();
        Ok(Self { entries })
    }
    fn cells(&self, id: &str, dtype: &str, count: usize) -> Result<Vec<Cell>, String> {
        let e = self
            .entries
            .get(id)
            .ok_or_else(|| format!("missing approved native boundary {id}"))?;
        if e.dtype != dtype || e.count != count {
            return Err(format!("native boundary type/shape {id}"));
        }
        Ok((0..count)
            .map(|element| Cell {
                semantic_id: id.into(),
                element,
                trace_index: e.offset + element,
            })
            .collect())
    }
    fn inputs(
        &self,
        tensors: &[(&str, &str, usize)],
    ) -> Result<(Graph, Vec<Cell>, Vec<Vec<NodeId>>), String> {
        let mut cells = Vec::new();
        let mut groups = Vec::new();
        for &(id, dt, n) in tensors {
            let start = cells.len();
            cells.extend(self.cells(id, dt, n)?);
            groups.push((start..start + n).collect());
        }
        Ok((Graph::new(cells.len()), cells, groups))
    }
    fn claims(&self, nodes: &[NodeId], id: &str, dtype: &str) -> Result<Vec<Claim>, String> {
        Ok(nodes
            .iter()
            .copied()
            .zip(self.cells(id, dtype, nodes.len())?)
            .map(|(node, cell)| Claim { node, cell })
            .collect())
    }
}
fn source_type_guards(case: &mut Case, l: &Layout) -> Result<(), String> {
    for (index, cell) in case.inputs.iter().enumerate() {
        let dtype = &l
            .entries
            .get(&cell.semantic_id)
            .ok_or("type guard source cell")?
            .dtype;
        if dtype == "bf16" {
            // Arithmetic BF16Cast itself constrains the low16 output bits;
            // anchoring it to the SAME original source word proves membership.
            // No FTZ: valid signed zeros and BF16 subnormals remain admissible.
            let node = case.graph.bf16_cast(index);
            case.claims.push(Claim {
                node,
                cell: cell.clone(),
            });
        } else if dtype == "bool" || dtype == "u8" || dtype == "u32" {
            return Err("raw Boolean/byte/UInt32 source requires raw Circuit guard stage".into());
        }
    }
    case.graph.outputs = case.claims.iter().map(|c| c.node).collect();
    Ok(())
}
fn path(pre: &str, e: &str) -> String {
    format!("{pre}{e}/out0")
}
fn finish(name: &str, mut graph: Graph, inputs: Vec<Cell>, claims: Vec<Claim>) -> Case {
    graph.outputs = claims.iter().map(|x| x.node).collect();
    Case {
        name: name.into(),
        graph,
        inputs,
        claims,
    }
}
fn norm_case(
    l: &Layout,
    name: &str,
    pre: &str,
    x: &str,
    gain: &str,
    targets: [&str; 5],
) -> Result<Case, String> {
    let x = path(pre, x);
    let gain = if gain.starts_with("root/") {
        gain.into()
    } else {
        path(pre, gain)
    };
    let (mut graph, inputs, n) = l.inputs(&[(&x, "f32", 64), (&gain, "bf16", 8)])?;
    let out = norm::append_fp32(&mut graph, &n[0], &n[1]).map_err(|_| "S8 norm construction")?;
    let fields = [
        (&out.sum_squares, "f32"),
        (&out.stabilized_variance, "f32"),
        (&out.inverse_rms, "f32"),
        (&out.normalized_bf16, "bf16"),
        (&out.output_bf16, "bf16"),
    ];
    let mut claims = Vec::new();
    for ((nodes, dt), target) in fields.into_iter().zip(targets) {
        claims.extend(l.claims(nodes, &path(pre, target), dt)?);
    }
    Ok(finish(name, graph, inputs, claims))
}
/// Every returned relation is fixed by the approved plan, not by private words.
/// Missing boundaries, altered plan IDs and tensor type/count changes refuse.
pub fn cases(layout: &Value) -> Result<Vec<Case>, String> {
    let l = Layout::new(layout)?;
    let mut out = vec![
        norm_case(
            &l,
            "input-rms-forward",
            F,
            "e0010:convert_element_type",
            "e0007:name",
            [
                "e0012:reduce_sum",
                "e0014:add",
                "e0015:rsqrt",
                "e0019:convert_element_type",
                "e0021:mul",
            ],
        )?,
        norm_case(
            &l,
            "post-attention-rms-forward",
            F,
            "e0085:convert_element_type",
            "e0008:name",
            [
                "e0087:reduce_sum",
                "e0089:add",
                "e0090:rsqrt",
                "e0094:convert_element_type",
                "e0096:mul",
            ],
        )?,
        norm_case(
            &l,
            "final-rms-forward",
            "root/",
            "e0080:convert_element_type",
            "root/e0013:convert_element_type/out0",
            [
                "e0083:reduce_sum",
                "e0085:add",
                "e0086:rsqrt",
                "e0092:convert_element_type",
                "e0094:mul",
            ],
        )?,
        norm_case(
            &l,
            "input-rms-remat",
            B,
            "e0010:convert_element_type",
            "e0007:name",
            [
                "e0013:reduce_sum",
                "e0015:add",
                "e0016:rsqrt",
                "e0022:convert_element_type",
                "e0024:mul",
            ],
        )?,
        norm_case(
            &l,
            "post-attention-rms-remat",
            B,
            "e0131:convert_element_type",
            "e0008:name",
            [
                "e0134:reduce_sum",
                "e0136:add",
                "e0137:rsqrt",
                "e0143:convert_element_type",
                "e0145:mul",
            ],
        )?,
    ];
    for (name, pre, gate, up, sigmoid, silu, hidden, back) in [
        (
            "mlp-forward",
            F,
            "e0102:convert_element_type",
            "e0109:convert_element_type",
            "e0103:jit/body/e0000:logistic",
            "e0103:jit/body/e0001:mul",
            "e0110:mul",
            false,
        ),
        (
            "mlp-remat-and-vjp",
            B,
            "e0151:convert_element_type",
            "e0158:convert_element_type",
            "e0152:jit/body/e0000:logistic",
            "e0152:jit/body/e0003:mul",
            "e0159:mul",
            true,
        ),
    ] {
        let gate = path(pre, gate);
        let up = path(pre, up);
        let incoming = path(pre, "e0167:reshape");
        let mut groups = vec![(&gate[..], "bf16", 128), (&up[..], "bf16", 128)];
        if back {
            groups.push((&incoming, "bf16", 128));
        }
        let (mut graph, inputs, n) = l.inputs(&groups)?;
        let f = mlp::append_forward(&mut graph, &n[0], &n[1])
            .map_err(|_| "MLP forward construction")?;
        let mut claims = l.claims(&f.sigmoid, &path(pre, sigmoid), "bf16")?;
        claims.extend(l.claims(&f.silu, &path(pre, silu), "bf16")?);
        claims.extend(l.claims(&f.hidden, &path(pre, hidden), "bf16")?);
        if back {
            let b =
                mlp::append_backward(&mut graph, &f, &n[2]).map_err(|_| "MLP VJP construction")?;
            claims.extend(l.claims(&b.gate_gradient, &path(pre, "e0177:jit"), "bf16")?);
            // The approved call-output alias is the SAME BF16 gate adjoint.
            // Pin its materialized body result too: the copy recipe inlines
            // later casts from that cell rather than from the outer jit name.
            // This adds an original-root equality, with no new arithmetic.
            claims.extend(l.claims(
                &b.gate_gradient,
                &path(pre, "e0177:jit/body/e0003:add_any"),
                "bf16",
            )?);
            claims.extend(l.claims(&b.up_gradient, &path(pre, "e0169:mul"), "bf16")?);
        }
        out.push(finish(name, graph, inputs, claims));
    }
    for (name, pre, q, k, qrot, qs, krot, back) in [
        (
            "rope-forward",
            F,
            "e0028:convert_element_type",
            "e0035:convert_element_type",
            "e0049:add",
            "e0060:mul",
            "e0056:add",
            false,
        ),
        (
            "rope-remat-and-vjp",
            B,
            "e0031:convert_element_type",
            "e0038:convert_element_type",
            "e0069:add",
            "e0104:mul",
            "e0090:add",
            true,
        ),
    ] {
        let q = path(pre, q);
        let k = path(pre, k);
        let dq = path(pre, "e0228:dot_general");
        let dk = path(pre, "e0227:dot_general");
        let mut groups = vec![(&q[..], "bf16", 64), (&k[..], "bf16", 64)];
        if back {
            groups.extend([(&dq[..], "bf16", 64), (&dk[..], "bf16", 64)]);
        }
        let (mut graph, inputs, n) = l.inputs(&groups)?;
        let f = rope::append_forward(&mut graph, &n[0], &n[1])
            .map_err(|_| "RoPE forward construction")?;
        let mut claims = l.claims(&f.q_rot_bf16, &path(pre, qrot), "bf16")?;
        claims.extend(l.claims(&f.q_rot_scaled, &path(pre, qs), "bf16")?);
        claims.extend(l.claims(&f.k_rot, &path(pre, krot), "bf16")?);
        if back {
            let b = rope::append_backward(&mut graph, &f, &n[2], &n[3])
                .map_err(|_| "RoPE VJP construction")?;
            claims.extend(l.claims(&b.q_scaled_grad_bf16, &path(pre, "e0229:mul"), "bf16")?);
            claims.extend(l.claims(&b.dq32, &path(pre, "e0248:add_any"), "bf16")?);
            claims.extend(l.claims(&b.dk32, &path(pre, "e0240:add_any"), "bf16")?);
        }
        out.push(finish(name, graph, inputs, claims));
    }
    for (name, pre, x, gain, dy, skip, rms, dx, dgain, kind) in [
        (
            "final-rms-vjp",
            "root/",
            "e0080:convert_element_type",
            "e0013:convert_element_type",
            "e0131:reshard",
            None,
            "e0147:convert_element_type",
            "e0147:convert_element_type",
            "e0135:reduce_sum",
            norm::Kind::Final,
        ),
        (
            "post-attention-rms-vjp",
            B,
            "e0131:convert_element_type",
            "e0008:name",
            "e0183:add_any",
            Some("input0012"),
            "e0199:convert_element_type",
            "e0200:add_any",
            "e0187:reduce_sum",
            norm::Kind::PostAttention,
        ),
        (
            "input-rms-vjp",
            B,
            "e0010:convert_element_type",
            "e0007:name",
            "e0270:add_any",
            Some("e0200:add_any"),
            "e0286:convert_element_type",
            "e0287:add_any",
            "e0274:reduce_sum",
            norm::Kind::Input,
        ),
    ] {
        let x = path(pre, x);
        let gain = path(pre, gain);
        let dy = path(pre, dy);
        let skip = skip.map(|id| {
            if id.starts_with("input") {
                format!("{pre}{id}")
            } else {
                path(pre, id)
            }
        });
        let mut tensors = vec![
            (&x[..], "f32", 64),
            (&gain[..], "bf16", 8),
            (&dy[..], "bf16", 64),
        ];
        if let Some(ref id) = skip {
            tensors.push((&id[..], "bf16", 64));
        }
        let (mut graph, inputs, n) = l.inputs(&tensors)?;
        let f = norm::append_fp32(&mut graph, &n[0], &n[1]).map_err(|_| "RMS VJP forward")?;
        let b = norm::append_backward(
            &mut graph,
            &f,
            &n[2],
            kind,
            if skip.is_some() { Some(&n[3]) } else { None },
        )
        .map_err(|_| "S8 RMS VJP")?;
        let mut claims = l.claims(&b.rms_dx, &path(pre, rms), "bf16")?;
        if rms != dx {
            claims.extend(l.claims(&b.dx, &path(pre, dx), "bf16")?);
        }
        claims.extend(l.claims(&b.dgain, &path(pre, dgain), "bf16")?);
        out.push(finish(name, graph, inputs, claims));
    }
    for case in &mut out {
        source_type_guards(case, &l)?;
    }
    Ok(out)
}

#[path = "trace_extra.rs"]
mod extra;
/// Adds explicit S8 attention/head/loss/embedding numerical cases. Numeric
/// comparison is required before any case enters a registered packet inventory.
pub fn extended_cases(layout: &Value) -> Result<Vec<Case>, String> {
    let l = Layout::new(layout)?;
    let mut out = cases(layout)?;
    let mut added = extra::cases(&l)?;
    for case in &mut added {
        source_type_guards(case, &l)?;
    }
    out.extend(added);
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn copied_plan_string_does_not_authorize_changed_layout() {
        let layout = json!({"schema":"deepseek-intermediate-trace-layout-v1","profile_id":PROFILE,"plan_sha256":PLAN,"entries":[]});
        assert!(cases(&layout).is_err());
    }
    #[test]
    fn bf16_source_guard_rejects_low_bits_and_keeps_signed_subnormals() {
        let source = Cell {
            semantic_id: "test/bf16".into(),
            element: 0,
            trace_index: 0,
        };
        let target = Cell {
            semantic_id: "test/output".into(),
            element: 0,
            trace_index: 1,
        };
        let mut graph = Graph::new(1);
        graph.outputs = vec![0];
        let mut case = Case {
            name: "typed-source-test".into(),
            graph,
            inputs: vec![source],
            claims: vec![Claim {
                node: 0,
                cell: target,
            }],
        };
        let l = Layout {
            entries: BTreeMap::from([(
                "test/bf16".into(),
                binding::Entry {
                    role: "test".into(),
                    dtype: "bf16".into(),
                    encoding: "bf16-expanded-f32-u32".into(),
                    shape: vec![1],
                    offset: 0,
                    count: 1,
                },
            )]),
        };
        source_type_guards(&mut case, &l).unwrap();
        assert_eq!(case.check(&[0x3f800001, 0x3f800001]).unwrap().mismatches, 1);
        for word in [0u32, 0x80000000, 0x00010000, 0x80010000, 0x3f800000] {
            assert_eq!(case.check(&[word, word]).unwrap().mismatches, 0);
        }
    }
    #[test]
    fn public_context_controls_are_not_secret_inputs() {
        let mut g = Graph::new(2);
        let n = g.operation(
            crate::private_training::fp32_graph::Op::Add,
            0,
            Some(1),
            None,
        );
        g.outputs = vec![n];
        let c = Case {
            name: "synthetic".into(),
            graph: g,
            inputs: vec![],
            claims: vec![],
        };
        assert_eq!(c.public_control_inputs(), vec![0, 0]);
        assert!(c.graph.eval(&c.public_control_inputs()).is_ok());
    }
}

fn compact_case(mut case: Case) -> Result<Case, String> {
    let sub = case
        .graph
        .subgraph(&case.graph.outputs)
        .map_err(|_| "native case subgraph")?;
    case.inputs = sub
        .input_indices
        .iter()
        .map(|&i| case.inputs[i].clone())
        .collect();
    for (claim, &node) in case.claims.iter_mut().zip(&sub.graph.outputs) {
        claim.node = node;
    }
    case.graph = sub.graph;
    Ok(case)
}
#[path = "trace_copy.rs"]
mod copy;
#[path = "trace_frontier.rs"]
mod frontier;
/// Partial native union including fixed public word-flow/permutation maps and
/// native unrounded cuts. Raw Boolean/byte/UInt32 ports remain a separate,
/// explicitly unsupported Circuit bridge, never an F32 metadata assertion.
pub fn composition_cases(layout: &Value) -> Result<Vec<Case>, String> {
    let l = Layout::new(layout)?;
    let mut out = extended_cases(layout)?;
    let mut added = frontier::cases(&l)?;
    added.push(copy::case(&l)?);
    for case in added {
        let mut case = compact_case(case)?;
        source_type_guards(&mut case, &l)?;
        out.push(case);
    }
    Ok(out)
}
