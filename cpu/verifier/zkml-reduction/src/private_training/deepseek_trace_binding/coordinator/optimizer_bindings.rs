//! Full792-coordinate FP32 optimizer component binding. Public counter/LR/mask
//! values are verifier-approved constants, not separately recommitted private
//! sources. All private state uses ORIGINAL incoming/outgoing allocations.
use super::super::{CAST, PAGE_DATA, canonical, entries, number, parse_root, prefix, sha};
use super::*;
use crate::private_training::{
    deepseek_exact_fp8::optimizer_fp32,
    fp32_graph::{Node, Op},
};
pub const PACKET_KIND: &str = "fp32-clip-adamw-stream-v1";
pub struct BoundOptimizer {
    pub statement: Statement,
    pub claimed_roles: Vec<String>,
    pub unclaimed_roles: Vec<String>,
}
struct Mapper<'a> {
    entries: &'a [super::super::Entry],
    anchors: Vec<Anchor>,
    seen: BTreeSet<(usize, usize, usize)>,
    coverage: BTreeMap<String, BTreeSet<usize>>,
}
impl Mapper<'_> {
    fn at(
        &mut self,
        role: &str,
        shape: &[usize],
        dtype: &str,
        index: usize,
        node: usize,
    ) -> Result<(), String> {
        let found = self
            .entries
            .iter()
            .filter(|e| e.role == role)
            .collect::<Vec<_>>();
        if found.len() != 1
            || found[0].shape != shape
            || found[0].dtype != dtype
            || index >= found[0].count
        {
            return Err(format!("missing/changed optimizer role {role}"));
        }
        let logical = found[0].offset + index;
        let origin = 6 + logical / PAGE_DATA;
        let cell = 24 + logical % PAGE_DATA;
        if self.seen.insert((node, origin, cell)) {
            self.anchors.push(Anchor {
                id: format!("{role}/{index}/node{node}"),
                node,
                origin,
                index: cell,
            });
        }
        self.coverage.entry(role.into()).or_default().insert(index);
        Ok(())
    }
    fn tensor(&mut self, role: &str, nodes: &[usize]) -> Result<(), String> {
        for (i, &node) in nodes.iter().enumerate() {
            self.at(role, &[nodes.len()], "f32", i, node)?;
        }
        Ok(())
    }
}
pub fn from_expected(
    expected: &Value,
    limits: streaming::Limits,
) -> Result<BoundOptimizer, String> {
    if expected["schema"] != "deepseek-original-optimizer-stream-expected-v1"
        || expected["packet_kind"] != PACKET_KIND
    {
        return Err("optimizer expected schema".into());
    }
    let step = number(&expected["binding"]["step"])?;
    if !(1..=2).contains(&step)
        || expected["completed_steps"] != json!(step - 1)
        || expected["learning_rate_bits"] != json!(0.0006f32.to_bits())
    {
        return Err("optimizer public step/LR identity".into());
    }
    let mask = (0..792).map(|i| i < 640 || i >= 728).collect::<Vec<_>>();
    if expected["decay_mask"] != json!(mask) {
        return Err("canonical704-coordinate decay mask".into());
    }
    let mut base = expected.clone();
    base["schema"] = json!("deepseek-original-trace-packet-expected-v1");
    base["packet_kind"] = json!(CAST);
    base["projection"] = json!(0);
    base["count"] = json!(1);
    base["masters_root"] = expected["incoming_private"]["masters"].clone();
    super::super::spec(&base)?;
    let (es, total) = entries(&expected["layout"])?;
    let mut originals = Vec::new();
    for (which, label) in [
        ("incoming_private", "incoming"),
        ("outgoing_private", "outgoing"),
    ] {
        for name in ["masters", "m", "v"] {
            originals.push(Origin {
                root: parse_root(&expected[which][name])?,
                prefix: Vec::new(),
                label: format!("registered-{label}-{name}"),
            });
        }
    }
    let b = &expected["binding"];
    for page in expected["trace_pages"]
        .as_array()
        .ok_or("trace page inventory")?
    {
        let i = number(&page["page_index"])?;
        let offset = i * PAGE_DATA;
        originals.push(Origin {
            root: parse_root(&page["descriptor"])?,
            prefix: prefix(
                i,
                offset,
                PAGE_DATA.min(total - offset),
                total,
                b["trace_header_sha256"].as_str().ok_or("trace header")?,
                b["trace_layout_sha256"].as_str().ok_or("trace layout")?,
            )?,
            label: format!("original-trace-page-{i}"),
        });
    }
    let recipe = optimizer_fp32::recipe(step - 1, &mask).map_err(|_| "optimizer recipe")?;
    let n = 792;
    let mut graph = Graph::new(4 * n);
    let mut remap = vec![usize::MAX; recipe.graph.nodes.len()];
    for (i, v) in remap.iter_mut().take(4 * n).enumerate() {
        *v = i;
    }
    for i in 0..3 {
        remap[4 * n + i] = graph.constant((step - 1) as u32);
    }
    remap[4 * n + 3] = graph.constant(0.0006f32.to_bits());
    for old in recipe.graph.input_len..recipe.graph.nodes.len() {
        remap[old] = graph
            .append_node_remapped(recipe.graph.nodes[old], &remap)
            .map_err(|_| "public optimizer control remap")?;
    }
    let mapped = |v: &[usize]| v.iter().map(|&i| remap[i]).collect::<Vec<_>>();
    let masters = mapped(&recipe.output.masters);
    let ms = mapped(&recipe.output.m);
    let vs = mapped(&recipe.output.v);
    let updates = mapped(&recipe.output.updates);
    let clipped = mapped(&recipe.output.clipped);
    graph.outputs = masters
        .iter()
        .chain(&ms)
        .chain(&vs)
        .chain(&updates)
        .copied()
        .chain([remap[recipe.output.norm]])
        .chain(clipped.iter().copied())
        .collect();
    let mut map = Mapper {
        entries: &es,
        anchors: Vec::new(),
        seen: BTreeSet::new(),
        coverage: BTreeMap::new(),
    };
    for (name, start, origin) in [
        ("masters", 0, 0),
        ("moment-m", 2 * n, 1),
        ("moment-v", 3 * n, 2),
    ] {
        let nodes = (start..start + n).collect::<Vec<_>>();
        for (i, &node) in nodes.iter().enumerate() {
            map.anchors.push(Anchor {
                id: format!("registered-incoming-{name}/{i}"),
                node,
                origin,
                index: i,
            });
        }
        map.tensor(&format!("optimizer.source.{name}"), &nodes)?;
    }
    map.tensor(
        "optimizer.source.gradients",
        &(n..2 * n).collect::<Vec<_>>(),
    )?;
    for (name, nodes, origin) in [("masters", &masters, 3), ("m", &ms, 4), ("v", &vs, 5)] {
        for (i, &node) in nodes.iter().enumerate() {
            map.anchors.push(Anchor {
                id: format!("registered-outgoing-{name}/{i}"),
                node,
                origin,
                index: i,
            });
        }
    }
    map.tensor("optimizer.masters.updated", &masters)?;
    map.tensor("optimizer.m.sum", &ms)?;
    map.tensor("optimizer.v.sum", &vs)?;
    map.tensor("optimizer.updates", &updates)?;
    map.tensor("optimizer.clip.result", &clipped)?;
    map.at(
        "optimizer.norm.sqrt",
        &[],
        "f32",
        0,
        remap[recipe.output.norm],
    )?;
    let normraw = match recipe.graph.nodes[recipe.output.norm] {
        Node::Flush { a } => a,
        _ => return Err("optimizer norm FTZ node".into()),
    };
    map.at("optimizer.norm.sqrt.rne32", &[], "f32", 0, remap[normraw])?;
    let mut acc = match recipe.graph.nodes.iter().find_map(|node| match node {
        Node::Operation {
            op: Op::Fma,
            a,
            b: Some(b),
            c: Some(c),
        } if *a == n && *b == n => Some(*c),
        _ => None,
    }) {
        Some(id) => id,
        None => return Err("optimizer norm prefix0".into()),
    };
    map.at(
        "optimizer.norm.fma-prefixes",
        &[n + 1],
        "f32",
        0,
        remap[acc],
    )?;
    for i in 0..n {
        let matches = recipe
            .graph
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(id, node)| {
                if *node
                    == (Node::Operation {
                        op: Op::Fma,
                        a: n + i,
                        b: Some(n + i),
                        c: Some(acc),
                    })
                {
                    Some(id)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        if matches.len() != 1
            || recipe.graph.nodes.get(matches[0] + 1) != Some(&Node::Flush { a: matches[0] })
        {
            return Err("optimizer canonical norm prefix".into());
        }
        acc = matches[0] + 1;
        map.at(
            "optimizer.norm.fma-prefixes",
            &[n + 1],
            "f32",
            i + 1,
            remap[acc],
        )?;
    }
    for i in 0..n {
        let q = match recipe.graph.nodes[recipe.output.clipped[i]] {
            Node::Select { when_false, .. } => when_false,
            _ => return Err("optimizer clipping selection".into()),
        };
        let raw = match recipe.graph.nodes[q] {
            Node::Flush { a } => a,
            _ => return Err("optimizer clipping FTZ".into()),
        };
        map.at("optimizer.clip.quotient", &[n], "f32", i, remap[q])?;
        map.at("optimizer.clip.quotient.rne32", &[n], "f32", i, remap[raw])?;
    }
    let claimed_roles = map
        .coverage
        .iter()
        .filter(|(r, c)| {
            es.iter()
                .find(|e| &e.role == *r)
                .is_some_and(|e| e.count == c.len())
        })
        .map(|(r, _)| r.clone())
        .collect::<Vec<_>>();
    let unclaimed_roles = es
        .iter()
        .filter(|e| e.role.starts_with("optimizer.") && !claimed_roles.contains(&e.role))
        .map(|e| e.role.clone())
        .collect::<Vec<_>>();
    let binding = json!({"scope":"complete792-fp32-optimizer-numeric-component","expected_sha256":sha(&canonical(expected)?),"registered_binding":expected["binding"],"public_completed_steps":step-1,"public_learning_rate_bits":0.0006f32.to_bits(),"public_decay_mask":mask,"claimed_roles":claimed_roles,"unclaimed_roles":unclaimed_roles,"all_trace_verified":false,"whole_training_verified":false});
    let controls = vec![0; 4 * n];
    let statement =
        Statement::new_streaming(&graph, originals, map.anchors, &controls, binding, limits)?;
    Ok(BoundOptimizer {
        statement,
        claimed_roles,
        unclaimed_roles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        let mut offset = 0;
        let mut entries = Vec::new();
        for (role, shape, dtype) in [
            (
                "projection-0.forward.compute-weight-bf16",
                vec![8, 8],
                "bf16",
            ),
            ("optimizer.source.masters", vec![792], "f32"),
            ("optimizer.source.gradients", vec![792], "f32"),
            ("optimizer.source.moment-m", vec![792], "f32"),
            ("optimizer.source.moment-v", vec![792], "f32"),
            ("optimizer.masters.updated", vec![792], "f32"),
            ("optimizer.m.sum", vec![792], "f32"),
            ("optimizer.v.sum", vec![792], "f32"),
            ("optimizer.updates", vec![792], "f32"),
            ("optimizer.clip.result", vec![792], "f32"),
            ("optimizer.norm.sqrt", vec![], "f32"),
            ("optimizer.norm.sqrt.rne32", vec![], "f32"),
            ("optimizer.norm.fma-prefixes", vec![793], "f32"),
            ("optimizer.clip.quotient", vec![792], "f32"),
            ("optimizer.clip.quotient.rne32", vec![792], "f32"),
        ] {
            let count = shape.iter().product::<usize>();
            entries.push(json!({"semantic_id":format!("SYNTHETIC/{role}"),"primitive":"SYNTHETIC-NOT-PROOF-VALID","scope":"unit","phase":"optimizer","role":role,"dtype":dtype,"shape":shape,"offset":offset,"count":count,"encoding":if dtype=="bf16"{"bf16-expanded-f32-u32"}else{"raw-u32"}}));
            offset += count;
        }
        let layout = json!({"schema":"deepseek-intermediate-trace-layout-v1","profile_id":super::super::super::PROFILE,"plan_sha256":"01".repeat(32),"entries":entries});
        let root = |v: u8| json!({"root":format!("{v:02x}").repeat(32),"variables":15,"hide":true});
        json!({"schema":"deepseek-original-optimizer-stream-expected-v1","packet_kind":PACKET_KIND,"binding":{"profile_id":super::super::super::PROFILE,"run_id":"SYNTHETIC-optimizer-metadata","step":1,"registration_digest":"02".repeat(32),"record_digest":"03".repeat(32),"trace_header_sha256":"04".repeat(32),"trace_layout_sha256":sha(&canonical(&layout).unwrap())},"layout":layout,"incoming_private":{"masters":root(10),"m":root(11),"v":root(12)},"outgoing_private":{"masters":root(13),"m":root(14),"v":root(15)},"trace_pages":[{"page_index":0,"logical_offset":0,"count":offset,"descriptor":root(16)}],"completed_steps":0,"learning_rate_bits":0.0006f32.to_bits(),"decay_mask":(0..792).map(|i|i<640||i>=728).collect::<Vec<_>>()})
    }
    #[test]
    fn full_optimizer_original_state_and_public_controls_are_explicit() {
        let v = fixture();
        let b = from_expected(
            &v,
            streaming::Limits {
                max_total_bytes: 1 << 40,
                max_events: 1 << 20,
            },
        )
        .unwrap();
        assert_eq!(b.statement.graph.input_len, 4 * 792);
        assert!(b.statement.plan.parts.len() > 2);
        assert!(b.statement.anchors.iter().any(|a| a.origin == 0));
        assert!(b.statement.anchors.iter().any(|a| a.origin == 5));
        assert!(
            b.claimed_roles
                .contains(&"optimizer.norm.fma-prefixes".to_owned())
        );
        let mut bad = v.clone();
        bad["learning_rate_bits"] = json!(0);
        assert!(
            from_expected(
                &bad,
                streaming::Limits {
                    max_total_bytes: 1 << 40,
                    max_events: 1 << 20
                }
            )
            .is_err()
        );
        let mut bad = v;
        bad["outgoing_private"]["m"] = bad["incoming_private"]["m"].clone();
        assert!(
            from_expected(
                &bad,
                streaming::Limits {
                    max_total_bytes: 1 << 40,
                    max_events: 1 << 20
                }
            )
            .is_err()
        );
    }
}
