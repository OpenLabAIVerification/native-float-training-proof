//! Verifier-owned master/cast and parameter-gradient collection boundaries.
//! OriginalBinding is an OBLIGATION: adapters must bind its TraceCell to the
//! externally approved original-state/public-batch source. Metadata is no proof.
use super::trace::{Case, Cell, Claim, LAYOUT_SHA256};
use crate::private_training::{
    deepseek_trace_binding as binding,
    fp32_graph::{Graph, NodeId},
};
use serde_json::Value;
use std::collections::BTreeMap;
pub const PARAMETER_OFFSETS: [usize; 12] =
    [0, 64, 128, 192, 256, 384, 512, 640, 648, 656, 664, 728];
pub const PARAMETER_WORDS: [usize; 12] = [64, 64, 64, 64, 128, 128, 128, 8, 8, 8, 64, 64];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalObject {
    Masters,
    MomentM,
    MomentV,
    Counters,
    LearningRate,
    Rng,
    PublicBatchTokens,
}
impl OriginalObject {
    pub fn label(self) -> &'static str {
        match self {
            Self::Masters => "masters",
            Self::MomentM => "m",
            Self::MomentV => "v",
            Self::Counters => "counters",
            Self::LearningRate => "lr",
            Self::Rng => "rng",
            Self::PublicBatchTokens => "public-batch.tokens",
        }
    }
    pub fn raw_words(self) -> bool {
        matches!(self, Self::Counters | Self::Rng | Self::PublicBatchTokens)
    }
}
#[derive(Clone, Debug)]
pub struct OriginalBinding {
    pub cell: Cell,
    pub object: OriginalObject,
    pub original_element: usize,
}
#[derive(Clone, Debug)]
pub struct ParameterGradientPort {
    pub parameter: usize,
    pub master_offset: usize,
    pub words: usize,
    pub source: String,
    pub cells: Vec<Cell>,
    pub output_bf16_round: bool,
}
#[derive(Clone, Debug)]
pub struct BoundaryRecipe {
    pub cases: Vec<Case>,
    pub original_sources: Vec<OriginalBinding>,
    pub outgoing_state: Vec<OriginalBinding>,
    pub required_sinks: Vec<Cell>,
    pub parameter_gradients: Vec<ParameterGradientPort>,
}
struct Layout {
    by_id: BTreeMap<String, binding::Entry>,
}
impl Layout {
    fn new(v: &Value) -> Result<Self, String> {
        if binding::sha(&binding::canonical(v)?) != LAYOUT_SHA256 {
            return Err("boundary approved layout digest".into());
        }
        let (es, total) = binding::entries(v)?;
        if total != 152646 || es.len() != 1949 {
            return Err("boundary trace census".into());
        }
        let by_id = v["entries"]
            .as_array()
            .unwrap()
            .iter()
            .zip(es)
            .map(|(v, e)| (v["semantic_id"].as_str().unwrap().to_owned(), e))
            .collect();
        Ok(Self { by_id })
    }
    fn cells(&self, id: &str, dtype: &str, n: usize) -> Result<Vec<Cell>, String> {
        let e = self.by_id.get(id).ok_or("missing boundary tensor")?;
        if e.dtype != dtype || e.count != n {
            return Err("boundary tensor type/count".into());
        }
        Ok((0..n)
            .map(|element| Cell {
                semantic_id: id.into(),
                element,
                trace_index: e.offset + element,
            })
            .collect())
    }
    fn role(&self, role: &str, dtype: &str, shape: &[usize]) -> Result<Vec<Cell>, String> {
        let found = self
            .by_id
            .iter()
            .filter(|(_, e)| e.role == role)
            .collect::<Vec<_>>();
        if found.len() != 1 || found[0].1.dtype != dtype || found[0].1.shape != shape {
            return Err("unique boundary role/shape".into());
        }
        self.cells(found[0].0, dtype, found[0].1.count)
    }
}
fn claim(nodes: &[NodeId], cells: Vec<Cell>) -> Vec<Claim> {
    nodes
        .iter()
        .copied()
        .zip(cells)
        .map(|(node, cell)| Claim { node, cell })
        .collect()
}
fn finish(name: &str, mut graph: Graph, inputs: Vec<Cell>, claims: Vec<Claim>) -> Case {
    graph.outputs = claims.iter().map(|c| c.node).collect();
    Case {
        name: name.into(),
        graph,
        inputs,
        claims,
    }
}
fn gradient_nodes(graph: &mut Graph) -> Vec<NodeId> {
    (0..792)
        .map(|i| if i >= 728 { graph.bf16_cast(i) } else { i })
        .collect()
}
/// The numerical Cases are not sufficient by themselves. ALL original_sources
/// require original-root/public-batch equality links in the final statement.
pub fn recipe(layout: &Value) -> Result<BoundaryRecipe, String> {
    let l = Layout::new(layout)?;
    let mut original_sources = Vec::new();
    let mut master_inputs = Vec::new();
    let mut master_targets = Vec::new();
    for p in 0..12 {
        let cells = l.cells(
            &format!("root/input{:04}", p + 2),
            "f32",
            PARAMETER_WORDS[p],
        )?;
        for c in &cells {
            original_sources.push(OriginalBinding {
                cell: c.clone(),
                object: OriginalObject::Masters,
                original_element: PARAMETER_OFFSETS[p] + c.element,
            });
        }
        master_inputs.extend(cells);
        master_targets.extend(l.cells(
            &format!("root/e{:04}:convert_element_type/out0", p + 4),
            "bf16",
            PARAMETER_WORDS[p],
        )?);
    }
    let mut cast_graph = Graph::new(792);
    let cast_nodes = (0..792)
        .map(|i| cast_graph.bf16_cast(i))
        .collect::<Vec<_>>();
    let cast_claims = claim(&cast_nodes, master_targets);
    let master_cast = finish(
        "all-original-master-native-bf16-copies",
        cast_graph,
        master_inputs,
        cast_claims,
    );
    for (id, dtype, n, object) in [
        ("root/input0014", "f32", 792, OriginalObject::MomentM),
        ("root/input0015", "f32", 792, OriginalObject::MomentV),
        ("root/input0016", "i32", 3, OriginalObject::Counters),
        ("root/input0019", "u32", 2, OriginalObject::Rng),
        ("root/input0020", "f32", 1, OriginalObject::LearningRate),
        (
            "root/input0017",
            "i32",
            8,
            OriginalObject::PublicBatchTokens,
        ),
    ] {
        for cell in l.cells(id, dtype, n)? {
            let original_element = cell.element;
            original_sources.push(OriginalBinding {
                cell,
                object,
                original_element,
            });
        }
    }
    let mut gradient_inputs = Vec::new();
    let mut parameter_gradients = Vec::new();
    for p in 0..12 {
        let (source, cells, round) = if p < 7 {
            let role = format!("projection-{p}.backward.dw.accumulator");
            let shape = match p {
                0..=3 => [8, 8],
                4 | 5 => [16, 8],
                6 => [8, 16],
                _ => unreachable!(),
            };
            let cells = l.role(&role, "f32", &shape)?;
            (role, cells, false)
        } else {
            let (id, dt, round) = match p {
                7 => (
                    "root/e0148:scan/iter0000/e0000:remat2/body/e0274:reduce_sum/out0",
                    "bf16",
                    false,
                ),
                8 => (
                    "root/e0148:scan/iter0000/e0000:remat2/body/e0187:reduce_sum/out0",
                    "bf16",
                    false,
                ),
                9 => ("root/e0135:reduce_sum/out0", "bf16", false),
                10 => ("root/e0152:scatter-add/out0", "bf16", false),
                11 => (
                    "root/e0129:shard_map/body/e0007:dot_general/out0",
                    "f32",
                    true,
                ),
                _ => unreachable!(),
            };
            (id.into(), l.cells(id, dt, PARAMETER_WORDS[p])?, round)
        };
        gradient_inputs.extend(cells.clone());
        parameter_gradients.push(ParameterGradientPort {
            parameter: p,
            master_offset: PARAMETER_OFFSETS[p],
            words: PARAMETER_WORDS[p],
            source,
            cells,
            output_bf16_round: round,
        });
    }
    let mut gradient_graph = Graph::new(792);
    let nodes = gradient_nodes(&mut gradient_graph);
    let mut gradient_claims = claim(&nodes, l.cells("root/e0182:concatenate/out0", "f32", 792)?);
    gradient_claims.extend(claim(
        &nodes,
        l.cells("root/e0185:pure_callback/host/source.gradients", "f32", 792)?,
    ));
    // The three gain reductions and embedding scatter are BF16 SOURCE words.
    // Same-original-cell cast claims enforce their type without applying FTZ.
    for i in 640..728 {
        let n = gradient_graph.bf16_cast(i);
        gradient_claims.push(Claim {
            node: n,
            cell: gradient_inputs[i].clone(),
        });
    }
    let gradient_collection = finish(
        "all-parameter-gradient-collection-to-optimizer",
        gradient_graph,
        gradient_inputs,
        gradient_claims,
    );
    // This fixed mask is public recipe data, independent of private model words.
    let mut mask_graph = Graph::new(0);
    let mask_nodes = (0..8)
        .map(|i| mask_graph.constant(if i < 7 { 0x3f800000 } else { 0 }))
        .collect::<Vec<_>>();
    let mask_claims = claim(&mask_nodes, l.cells("root/input0018", "f32", 8)?);
    let mask = finish(
        "public-seven-position-loss-mask",
        mask_graph,
        Vec::new(),
        mask_claims,
    );
    let mut outgoing_state = Vec::new();
    for (id, dtype, n, object) in [
        (
            "root/e0185:pure_callback/out0",
            "f32",
            792,
            OriginalObject::Masters,
        ),
        (
            "root/e0185:pure_callback/out1",
            "f32",
            792,
            OriginalObject::MomentM,
        ),
        (
            "root/e0185:pure_callback/out2",
            "f32",
            792,
            OriginalObject::MomentV,
        ),
        ("root/e0209:add/out0", "i32", 3, OriginalObject::Counters),
        ("root/e0003:unstack/out1", "u32", 2, OriginalObject::Rng),
        ("root/input0020", "f32", 1, OriginalObject::LearningRate),
    ] {
        for cell in l.cells(id, dtype, n)? {
            let original_element = cell.element;
            outgoing_state.push(OriginalBinding {
                cell,
                object,
                original_element,
            });
        }
    }
    let mut required_sinks = l.cells("root/e0123:add/out0", "f32", 1)?;
    required_sinks.extend(l.cells("root/e0182:concatenate/out0", "f32", 792)?);
    required_sinks.extend(outgoing_state.iter().map(|b| b.cell.clone()));
    Ok(BoundaryRecipe {
        cases: vec![master_cast, gradient_collection, mask],
        original_sources,
        outgoing_state,
        required_sinks,
        parameter_gradients,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parameter_partition_covers_exact_792_words() {
        let mut end = 0;
        for (&start, &n) in PARAMETER_OFFSETS.iter().zip(&PARAMETER_WORDS) {
            assert_eq!(start, end);
            end += n;
        }
        assert_eq!(end, 792);
    }
    #[test]
    fn projection_cotangent_keeps_low16_and_native_head_rounds() {
        let mut g = Graph::new(792);
        let out = gradient_nodes(&mut g);
        g.outputs = out.clone();
        let mut x = vec![0u32; 792];
        x[0] = 0x3f800001;
        x[728] = 0x3f800001;
        x[1] = 0x80000000;
        let v = g.eval(&x).unwrap();
        assert_eq!(v[out[0]], 0x3f800001);
        assert_eq!(v[out[1]], 0x80000000);
        assert_eq!(v[out[728]], 0x3f800000);
    }
    #[test]
    fn original_raw_sources_stay_outside_float_graph() {
        assert!(OriginalObject::Rng.raw_words());
        assert!(OriginalObject::Counters.raw_words());
        assert!(OriginalObject::PublicBatchTokens.raw_words());
        assert!(!OriginalObject::Masters.raw_words());
    }
}

/// Membership guards do not produce a value from an independent computation;
/// exclude these edges when classifying the required-sink producer frontier.
pub fn is_source_type_guard(case: &Case, claim: &Claim) -> bool {
    matches!(case.graph.nodes[claim.node],crate::private_training::fp32_graph::Node::Bf16Cast{a} if a<case.graph.input_len && case.inputs[a].trace_index==claim.cell.trace_index)
}
