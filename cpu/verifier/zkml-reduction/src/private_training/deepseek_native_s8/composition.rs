//! A single verifier-owned PARTIAL native relation over the declared Case
//! inventory. All shared logical cells refer to the same ORIGINAL trace word.
//! This includes no projection/optimizer/state relation unless supplied as an
//! independently approved Case. It must never stand in for complete training.
use super::trace::{Case, Cell};
use crate::private_training::fp32_graph::{Graph, NodeId, MAX_GRAPH_NODES};
use std::collections::{BTreeMap, BTreeSet};
const MAX_CASES: usize = 64;
// Hardpinned approved trace census; local numeric source-cell cap only.
const MAX_CELLS: usize = 152646;
const MAX_CLAIMS: usize = 131072;
const MAX_TRACE_WORDS: usize = 24 * ((1 << 14) - 24);
#[derive(Clone, Debug)]
pub struct Output {
    pub node: NodeId,
    pub cell: Cell,
}
#[derive(Clone, Debug)]
pub struct Composition {
    pub graph: Graph,
    pub inputs: Vec<Cell>,
    pub outputs: Vec<Output>,
    pub case_names: Vec<String>,
    controls: Vec<u32>,
}
impl Composition {
    /// Public valid control values derive exclusively from a zero seed and the
    /// approved component rules. This function never reads captured private words.
    pub fn public_control_inputs(&self) -> Vec<u32> {
        self.controls.clone()
    }
    /// Local numerical check only. A cryptographic verifier must independently
    /// rebuild this graph/inventory and bind EACH input/output to original roots.
    pub fn check(&self, trace_words: &[u32]) -> Result<(), String> {
        let input = self
            .inputs
            .iter()
            .map(|c| {
                trace_words
                    .get(c.trace_index)
                    .copied()
                    .ok_or("composed trace input range".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.graph
            .eval(&input)
            .map(|_| ())
            .map_err(|_| "composed native trace relation refused".into())
    }
}
fn same_cell(a: &Cell, b: &Cell) -> bool {
    a.semantic_id == b.semantic_id && a.element == b.element && a.trace_index == b.trace_index
}
/// Every component output is asserted equal to the exact SAME committed trace
/// cell used by its consumers. There is no alternate intermediate commitment,
/// public private-value hash, sampled equality or endpoint-only substitute.
pub fn build(cases: &[Case]) -> Result<Composition, String> {
    if cases.is_empty() || cases.len() > MAX_CASES {
        return Err("native composition case admission".into());
    }
    let mut names = BTreeSet::new();
    let mut cells = BTreeMap::<usize, Cell>::new();
    let mut estimate = 0usize;
    let mut claim_count = 0usize;
    for case in cases {
        if case.name.is_empty()
            || case.name.len() > 2048
            || case.claims.is_empty()
            || case.claims.len() > MAX_CLAIMS
            || !names.insert(case.name.clone())
            || case.inputs.len() != case.graph.input_len
        {
            return Err("native composition case identity/inputs".into());
        }
        case.graph
            .validate()
            .map_err(|_| "native composition source graph")?;
        if case.graph.outputs != case.claims.iter().map(|c| c.node).collect::<Vec<_>>() {
            return Err("native composition complete case output inventory".into());
        }
        estimate = estimate
            .checked_add(case.graph.nodes.len() - case.graph.input_len)
            .ok_or("native graph census overflow")?;
        claim_count = claim_count
            .checked_add(case.claims.len())
            .ok_or("native claim census overflow")?;
        for cell in case
            .inputs
            .iter()
            .chain(case.claims.iter().map(|c| &c.cell))
        {
            if cell.trace_index >= MAX_TRACE_WORDS
                || cell.semantic_id.is_empty()
                || cell.semantic_id.len() > 2048
            {
                return Err("native composition cell admission".into());
            }
            if let Some(old) = cells.get(&cell.trace_index) {
                if !same_cell(old, cell) {
                    return Err("native composition conflicting trace cell".into());
                }
            } else {
                if cells.len() >= MAX_CELLS {
                    return Err(format!(
                        "native composition cell admission: observed={} cap={}",
                        cells.len() + 1,
                        MAX_CELLS
                    ));
                }
                cells.insert(cell.trace_index, cell.clone());
            }
        }
    }
    if cells.len() > MAX_CELLS
        || claim_count > MAX_CLAIMS
        || estimate
            .checked_add(cells.len())
            .and_then(|n| n.checked_add(claim_count))
            .ok_or("native graph census overflow")?
            > MAX_GRAPH_NODES
    {
        return Err(format!("native composition graph admission: cells={} cap={}, claims={} cap={}, nodes_bound={} cap={}",cells.len(),MAX_CELLS,claim_count,MAX_CLAIMS,estimate.saturating_add(cells.len()).saturating_add(claim_count),MAX_GRAPH_NODES));
    }
    let inputs = cells.into_values().collect::<Vec<_>>();
    let positions = inputs
        .iter()
        .enumerate()
        .map(|(i, c)| (c.trace_index, i))
        .collect::<BTreeMap<_, _>>();
    let mut graph = Graph::new(inputs.len());
    let mut outputs = Vec::with_capacity(claim_count);
    for case in cases {
        let mut map = vec![usize::MAX; case.graph.nodes.len()];
        for (i, cell) in case.inputs.iter().enumerate() {
            map[i] = positions[&cell.trace_index];
        }
        for old in case.graph.input_len..case.graph.nodes.len() {
            map[old] = graph
                .append_node_remapped(case.graph.nodes[old], &map)
                .map_err(|_| "native composition graph remap")?;
        }
        for claim in &case.claims {
            let node = graph.assert_equal(map[claim.node], positions[&claim.cell.trace_index]);
            outputs.push(Output {
                node,
                cell: claim.cell.clone(),
            });
        }
    }
    graph.outputs = outputs.iter().map(|o| o.node).collect();
    graph
        .validate()
        .map_err(|_| "native composed graph validation")?;
    // A PUBLIC numerical fixture supplies context controls for exact circuit shape
    // construction. It is not an alleged model trace or a private training step.
    let length = inputs.last().map(|c| c.trace_index + 1).unwrap_or(0);
    let mut public_words = vec![0u32; length];
    let mut stable = false;
    for _ in 0..=cases.len() * 4 {
        let mut changed = false;
        for case in cases {
            let v = case
                .inputs
                .iter()
                .map(|c| public_words[c.trace_index])
                .collect::<Vec<_>>();
            let values = case
                .graph
                .eval(&v)
                .map_err(|_| "native public control fixture outside component domain")?;
            for claim in &case.claims {
                let word = values[claim.node];
                changed |= public_words[claim.cell.trace_index] != word;
                public_words[claim.cell.trace_index] = word;
            }
        }
        if !changed {
            stable = true;
            break;
        }
    }
    if !stable {
        return Err("native public control fixture did not stabilize".into());
    }
    let controls = inputs
        .iter()
        .map(|c| public_words[c.trace_index])
        .collect::<Vec<_>>();
    graph
        .eval(&controls)
        .map_err(|_| "native public controls violate composed relation")?;
    Ok(Composition {
        graph,
        inputs,
        outputs,
        case_names: cases.iter().map(|c| c.name.clone()).collect(),
        controls,
    })
}
#[cfg(test)]
mod tests {
    use super::super::trace::Claim;
    use super::*;
    use crate::private_training::fp32_graph::Op;
    fn cell(i: usize) -> Cell {
        Cell {
            semantic_id: format!("public-test/cell-{i}"),
            element: 0,
            trace_index: i,
        }
    }
    fn cases() -> Vec<Case> {
        let mut a = Graph::new(2);
        let n = a.operation(Op::Add, 0, Some(1), None);
        a.outputs = vec![n];
        let mut b = Graph::new(2);
        let m = b.operation(Op::Mul, 0, Some(1), None);
        b.outputs = vec![m];
        vec![
            Case {
                name: "sum".into(),
                graph: a,
                inputs: vec![cell(0), cell(1)],
                claims: vec![Claim {
                    node: n,
                    cell: cell(2),
                }],
            },
            Case {
                name: "product".into(),
                graph: b,
                inputs: vec![cell(2), cell(3)],
                claims: vec![Claim {
                    node: m,
                    cell: cell(4),
                }],
            },
        ]
    }
    #[test]
    fn same_endpoints_wrong_internal_word_refuses() {
        let c = build(&cases()).unwrap();
        let mut words = [1f32, 2., 3., 4., 12.].map(f32::to_bits);
        assert!(c.check(&words).is_ok());
        words[2] = 5f32.to_bits();
        assert!(c.check(&words).is_err());
        assert!(c.graph.eval(&c.public_control_inputs()).is_ok());
    }
    #[test]
    fn duplicate_case_and_conflicting_cell_refuse() {
        let mut a = cases();
        a[1].name = a[0].name.clone();
        assert!(build(&a).is_err());
        let mut a = cases();
        a[1].inputs[0].semantic_id = "different-source".into();
        assert!(build(&a).is_err());
    }
}
