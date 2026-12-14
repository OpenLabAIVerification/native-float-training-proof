//! Public canonical splitting for verifier-owned FP32 graphs. This planner is
//! independent of captured values and never constructs all packet Programs.
//! A plan is coverage metadata; acceptance additionally needs every approved
//! Program, arithmetic proof and authenticated view-tree edge. No complete
//! transformer producer is implied by the existence of this plan.
use super::{PAGE_DATA, canonical, sha};
use crate::private_training::{
    argument,
    fp32_graph::Graph,
    tiny_transformer_layout::{BASE_COST, INPUT_COST, Shape, node_cost},
};
use serde_json::json;
use std::collections::BTreeSet;
pub const POLICY:&[u8]=b"deepseek-trace-graph-packets-v1;ordered-greedy-prefix;all-node-outputs;immediate-external-dependencies;historical-conservative-node-cost;shared-fp32-lowering;ports-plus-one-at-most16384;native-cap5;view-fanout4;full-training-acceptance-requires-complete-approved-inventory\0";
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub first: usize,
    pub end: usize,
    pub sources: Vec<usize>,
    pub ports: Vec<usize>,
    pub estimated: Shape,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub graph_sha256: String,
    pub policy_sha256: String,
    pub inputs: usize,
    pub nodes: usize,
    pub outputs: Vec<usize>,
    pub parts: Vec<Part>,
}
impl Plan {
    /// Caller must reconstruct `graph` from its approved recipe. A digest does
    /// not authorize an arbitrary caller-provided graph or changed optimizer.
    pub fn from_approved_graph(graph: &Graph) -> Result<Self, String> {
        graph.validate().map_err(|_| "approved graph")?;
        if graph.nodes.len() > (1 << 20) {
            return Err("graph node cap".into());
        }
        let mut parts = Vec::new();
        let mut first = graph.input_len;
        let mut at = first;
        let mut external = BTreeSet::new();
        let mut operations = BASE_COST;
        while at < graph.nodes.len() {
            let extra = graph.nodes[at]
                .dependencies()
                .into_iter()
                .filter(|&i| i < first && !external.contains(&i))
                .collect::<BTreeSet<_>>();
            let n = external.len() + extra.len();
            let cost = operations.plus(node_cost(graph.nodes[at]));
            let total = cost.plus(INPUT_COST.times(n));
            if !total.supported() || n + at + 1 - first + 1 > PAGE_DATA + 24 {
                if at == first {
                    return Err("single node exceeds public packet cap".into());
                }
                parts.push(finish(first, at, &external, operations));
                first = at;
                operations = BASE_COST;
                external.clear();
            } else {
                external.extend(extra);
                operations = cost;
                at += 1;
            }
        }
        if first < graph.nodes.len() {
            parts.push(finish(first, graph.nodes.len(), &external, operations));
        }
        let p = Self {
            graph_sha256: graph
                .digest()
                .map_err(|_| "graph digest")?
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
            policy_sha256: sha(POLICY),
            inputs: graph.input_len,
            nodes: graph.nodes.len(),
            outputs: graph.outputs.clone(),
            parts,
        };
        p.coverage()?;
        Ok(p)
    }
    pub fn coverage(&self) -> Result<(), String> {
        let mut at = self.inputs;
        for p in &self.parts {
            if p.first != at
                || p.end <= at
                || p.end > self.nodes
                || !p.estimated.supported()
                || p.ports.len() + 1 > 1 << 14
            {
                return Err("packet coverage/cap".into());
            }
            if p.sources.windows(2).any(|w| w[0] >= w[1])
                || p.sources.iter().any(|&i| i >= p.first)
                || p.ports
                    != p.sources
                        .iter()
                        .copied()
                        .chain(p.first..p.end)
                        .collect::<Vec<_>>()
            {
                return Err("packet source/output ordering".into());
            }
            at = p.end;
        }
        if at != self.nodes || self.outputs.iter().any(|&i| i >= self.nodes) {
            return Err("complete node/output coverage".into());
        }
        Ok(())
    }
    pub fn validate(&self, approved: &Graph) -> Result<(), String> {
        if self != &Self::from_approved_graph(approved)? {
            return Err("noncanonical packet plan".into());
        }
        Ok(())
    }
    pub fn digest(&self) -> Result<String, String> {
        self.coverage()?;
        Ok(sha(&canonical(
            &json!({"schema":"deepseek-canonical-trace-graph-plan-v1","graph":self.graph_sha256,"policy":self.policy_sha256,"inputs":self.inputs,"nodes":self.nodes,"outputs":self.outputs,"parts":self.parts.iter().map(|p|json!({"first":p.first,"end":p.end,"sources":p.sources,"ports":p.ports,"cost":[p.estimated.wires,p.estimated.linear,p.estimated.mul,p.estimated.bytes]})).collect::<Vec<_>>()}),
        )?))
    }
    pub fn graph_for_part(&self, approved: &Graph, index: usize) -> Result<Graph, String> {
        self.validate(approved)?;
        let p = self.parts.get(index).ok_or("packet index")?;
        let mut graph = Graph::new(p.sources.len());
        let mut map = vec![usize::MAX; p.end];
        for (i, &n) in p.sources.iter().enumerate() {
            map[n] = i;
        }
        for n in p.first..p.end {
            map[n] = graph
                .append_node_remapped(approved.nodes[n], &map)
                .map_err(|_| "packet node remap")?;
            graph.outputs.push(map[n]);
        }
        graph.validate().map_err(|_| "local graph")?;
        Ok(graph)
    }
    /// Compile exactly one bounded packet, then compare its actual cost to the
    /// conservative public bound and native inverse-kernel admission caps.
    pub fn compile_part(
        &self,
        approved: &Graph,
        index: usize,
        global_values: &[u32],
    ) -> Result<crate::private_training::fp32_graph::Compiled, String> {
        if global_values.len() != self.nodes {
            return Err("global node values".into());
        }
        let graph = self.graph_for_part(approved, index)?;
        let p = &self.parts[index];
        let inputs = p
            .sources
            .iter()
            .map(|&i| global_values[i])
            .collect::<Vec<_>>();
        let c = graph
            .compile_with_lowering(
                &inputs,
                crate::private_training::fp32_graph::Fp32Lowering::SharedDecodeV1,
            )
            .map_err(|_| "packet compile")?;
        if !p.estimated.bounds(Shape::of(&c.circuit.program)) {
            return Err("conservative packet cost exceeded".into());
        }
        argument::program_chunks(&c.circuit.program).map_err(|_| "native packet admission")?;
        Ok(c)
    }
}
fn finish(first: usize, end: usize, external: &BTreeSet<usize>, operations: Shape) -> Part {
    let sources = external.iter().copied().collect::<Vec<_>>();
    let ports = sources.iter().copied().chain(first..end).collect();
    Part {
        first,
        end,
        sources,
        ports,
        estimated: operations.plus(INPUT_COST.times(external.len())),
    }
}
/// Canonical balanced four-way replication tree. Each original page participates
/// once, every internal allocation participates in at most a parent and child
/// equality join, and each leaf once more in its arithmetic proof (<=2 total).
/// Producer/verifier must authenticate EVERY edge; this is not an equality proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewNode {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub consumer: Option<usize>,
}
pub fn view_tree(consumers: usize) -> Result<Vec<ViewNode>, String> {
    if consumers == 0 || consumers > 65536 {
        return Err("view consumer cap".into());
    }
    let mut tree = vec![ViewNode {
        parent: None,
        children: Vec::new(),
        consumer: None,
    }];
    let mut todo = vec![(0, 0, consumers)];
    while let Some((node, start, end)) = todo.pop() {
        if end - start == 1 {
            tree[node].consumer = Some(start);
            continue;
        }
        let width = (end - start).div_ceil(4);
        for a in (start..end).step_by(width) {
            let child = tree.len();
            tree.push(ViewNode {
                parent: Some(node),
                children: Vec::new(),
                consumer: None,
            });
            tree[node].children.push(child);
            todo.push((child, a, (a + width).min(end)));
        }
    }
    Ok(tree)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::{deepseek_exact_fp8::optimizer_fp32, fp32_graph::Op};
    #[test]
    fn optimizer792_canonical_coverage_without_programs() {
        let r = optimizer_fp32::recipe(0, &vec![true; 792]).unwrap();
        let p = Plan::from_approved_graph(&r.graph).unwrap();
        assert!(p.parts.len() > 1);
        p.validate(&r.graph).unwrap();
        let mut bad = p.clone();
        bad.parts[0].end -= 1;
        assert!(bad.coverage().is_err());
    }
    #[test]
    fn bounded_packet_graph_matches_all_outputs() {
        let mut g = Graph::new(2);
        let z = g.operation(Op::Add, 0, Some(1), None);
        g.outputs = vec![z];
        let p = Plan::from_approved_graph(&g).unwrap();
        let values = g.eval(&[1f32.to_bits(), 2f32.to_bits()]).unwrap();
        let c = p.compile_part(&g, 0, &values).unwrap();
        c.circuit.check().unwrap();
        assert_eq!(c.output_words.len(), g.nodes.len() - 2);
    }
    #[test]
    fn view_tree_complete_and_two_opening_safe() {
        for n in [1, 2, 5, 63, 792, 4096] {
            let t = view_tree(n).unwrap();
            let leaves = t.iter().filter_map(|v| v.consumer).collect::<BTreeSet<_>>();
            assert_eq!(leaves, (0..n).collect());
            for (i, v) in t.iter().enumerate() {
                assert!(v.children.len() <= 4);
                for &c in &v.children {
                    assert_eq!(t[c].parent, Some(i));
                }
                assert!(
                    usize::from(v.parent.is_some())
                        + usize::from(!v.children.is_empty())
                        + usize::from(v.consumer.is_some())
                        <= 2
                );
            }
        }
    }
}

/// Explicit global-bundle rolling forest: one consumer leaf and one retained
/// future subtree per expansion (last expansion has two leaves). This costs
/// more copy events than the balanced tree but keeps <=one pending copy per
/// physical source between consumers. It is separately bound in bundle identity.
pub fn view_chain(consumers: usize) -> Result<Vec<ViewNode>, String> {
    if consumers == 0 || consumers > 65536 {
        return Err("rolling view consumer cap".into());
    }
    if consumers == 1 {
        return Ok(vec![ViewNode {
            parent: None,
            children: Vec::new(),
            consumer: Some(0),
        }]);
    }
    let mut tree = vec![ViewNode {
        parent: None,
        children: Vec::new(),
        consumer: None,
    }];
    for i in 0..consumers - 1 {
        let parent = 2 * i;
        let leaf = tree.len();
        tree.push(ViewNode {
            parent: Some(parent),
            children: Vec::new(),
            consumer: Some(i),
        });
        let next = tree.len();
        tree.push(ViewNode {
            parent: Some(parent),
            children: Vec::new(),
            consumer: if i + 2 == consumers {
                Some(i + 1)
            } else {
                None
            },
        });
        tree[parent].children = vec![leaf, next];
    }
    Ok(tree)
}
