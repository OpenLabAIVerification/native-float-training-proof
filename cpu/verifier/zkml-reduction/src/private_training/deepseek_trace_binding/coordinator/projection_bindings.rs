//! Public, value-independent role map for the seven pinned S8 projections.
//! It connects ORIGINAL masters and ORIGINAL trace cells to ONE hybrid recipe
//! inventory, including all y/dX/dW and supported semantic intermediate words.
//! Code bytes and signed-i64 diagnostic limbs are explicitly UNCLAIMED; no
//! all-trace, physical-execution or full-training correctness is accepted.
use super::super::{CAST, PAGE_DATA, canonical, entries, number, parse_root, prefix, sha};
use super::*;
use crate::private_training::deepseek_trace_binding::projection::{ProjectionPlan, Relation};
pub const PACKET_KIND: &str = "online-e4-projection-stream-v1";
pub struct BoundProjection {
    pub statement: Statement,
    pub claimed_roles: Vec<String>,
    pub unclaimed_roles: Vec<String>,
}
struct Mapper<'a> {
    entries: &'a [super::super::Entry],
    anchors: Vec<Anchor>,
    seen: BTreeSet<(usize, usize, usize)>,
    coverage: BTreeMap<String, BTreeSet<usize>>,
    forward_replay: Option<(String, String)>,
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
        let replay = self.forward_replay.as_ref().and_then(|(primary, replay)| {
            role.strip_prefix(primary)
                .map(|tail| format!("{replay}{tail}"))
        });
        self.at_one(role, shape, dtype, index, node)?;
        if let Some(replay) = replay {
            self.at_one(&replay, shape, dtype, index, node)?;
        }
        Ok(())
    }
    fn at_one(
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
            return Err(format!(
                "missing/ambiguous/changed approved projection role {role}"
            ));
        }
        let logical = found[0].offset + index;
        let origin = 1 + logical / PAGE_DATA;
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
    fn tensor(
        &mut self,
        role: &str,
        shape: &[usize],
        dtype: &str,
        nodes: &[usize],
    ) -> Result<(), String> {
        if shape.iter().product::<usize>() != nodes.len() {
            return Err("projection role tensor size".into());
        }
        for (i, &node) in nodes.iter().enumerate() {
            self.at(role, shape, dtype, i, node)?;
        }
        Ok(())
    }
}
fn pair(label: &str, prefix: &str) -> Result<(usize, usize), String> {
    let v = label
        .strip_prefix(prefix)
        .ok_or("matrix packet label")?
        .split('.')
        .map(|s| s.parse::<usize>().map_err(|_| "matrix index"))
        .collect::<Result<Vec<_>, _>>()?;
    if v.len() != 2 {
        return Err("matrix label arity".into());
    }
    Ok((v[0], v[1]))
}
pub fn from_expected(
    expected: &Value,
    limits: streaming::Limits,
) -> Result<BoundProjection, String> {
    if expected["schema"] != "deepseek-original-projection-stream-expected-v1"
        || expected["packet_kind"] != PACKET_KIND
    {
        return Err("projection stream external expected schema".into());
    }
    let p = number(&expected["projection"])?;
    let projection = ProjectionPlan::for_projection(p)?;
    let (m, n, k) = (projection.m, projection.n, projection.k);
    let mut base = expected.clone();
    base["schema"] = json!("deepseek-original-trace-packet-expected-v1");
    base["packet_kind"] = json!(CAST);
    base["count"] = json!(1);
    super::super::spec(&base)?;
    let (es, total) = entries(&expected["layout"])?;
    let binding = &expected["binding"];
    let mut originals = vec![Origin {
        root: parse_root(&expected["masters_root"])?,
        prefix: Vec::new(),
        label: "registered-incoming-masters".into(),
    }];
    for page in expected["trace_pages"]
        .as_array()
        .ok_or("trace page inventory")?
    {
        let i = number(&page["page_index"])?;
        let offset = i * PAGE_DATA;
        let count = PAGE_DATA.min(total - offset);
        originals.push(Origin {
            root: parse_root(&page["descriptor"])?,
            prefix: prefix(
                i,
                offset,
                count,
                total,
                binding["trace_header_sha256"]
                    .as_str()
                    .ok_or("trace header")?,
                binding["trace_layout_sha256"]
                    .as_str()
                    .ok_or("trace layout")?,
            )?,
            label: format!("original-trace-page-{i}"),
        });
    }
    let mut map = Mapper {
        entries: &es,
        anchors: Vec::new(),
        seen: BTreeSet::new(),
        coverage: BTreeMap::new(),
        forward_replay: Some((
            format!("projection-{p}.forward."),
            format!("projection-{p}.forward-remat."),
        )),
    };
    let f = format!("projection-{p}.forward");
    let b = format!("projection-{p}.backward");
    let offset = match p {
        0..=3 => p * 64,
        4 => 256,
        5 => 384,
        6 => 512,
        _ => return Err("projection index".into()),
    };
    map.tensor(
        &format!("{f}.input"),
        &[m, k],
        "f32",
        &(0..m * k).collect::<Vec<_>>(),
    )?;
    for i in 0..n * k {
        let node = m * k + i;
        map.anchors.push(Anchor {
            id: format!("registered-master/{i}"),
            node,
            origin: 0,
            index: offset + i,
        });
    }
    map.tensor(
        &format!("{f}.master-weight"),
        &[n, k],
        "f32",
        &(m * k..m * k + n * k).collect::<Vec<_>>(),
    )?;
    map.tensor(
        &format!("{b}.incoming-bf16"),
        &[m, n],
        "bf16",
        &(m * k + n * k..projection.source_words).collect::<Vec<_>>(),
    )?;
    for s in &projection.stages {
        if s.label == "source-bf16-views" {
            map.tensor(
                &format!("{f}.compute-input-bf16"),
                &[m, k],
                "bf16",
                &s.outputs[..m * k],
            )?;
            map.tensor(
                &format!("{f}.compute-weight-bf16"),
                &[n, k],
                "bf16",
                &s.outputs[m * k..m * k + n * k],
            )?;
            map.tensor(
                &format!("{b}.incoming-bf16"),
                &[m, n],
                "bf16",
                &s.outputs[m * k + n * k..],
            )?;
            continue;
        }
        let quant = if let Some(row) = s.label.strip_prefix("forward.X.") {
            Some((
                format!("{f}.input-quant"),
                m,
                k,
                row.parse::<usize>().map_err(|_| "quant row")?,
                false,
            ))
        } else if s.label == "forward.weight-block" {
            Some((format!("{f}.weight-quant"), n, k, 0, true))
        } else if let Some(row) = s.label.strip_prefix("dX.D.") {
            Some((
                format!("{b}.incoming-quant"),
                m,
                n,
                row.parse::<usize>().map_err(|_| "quant row")?,
                false,
            ))
        } else if let Some(row) = s.label.strip_prefix("dW.D-transpose.") {
            Some((
                format!("{b}.dw.incoming-transpose-quant"),
                n,
                m,
                row.parse::<usize>().map_err(|_| "quant row")?,
                false,
            ))
        } else if let Some(row) = s.label.strip_prefix("dW.cached-X-transpose.") {
            Some((
                format!("{b}.dw.saved-input-transpose-quant"),
                k,
                m,
                row.parse::<usize>().map_err(|_| "quant row")?,
                false,
            ))
        } else {
            None
        };
        if let Some((role, rows, cols, row, weights)) = quant {
            let count = s.inputs.len();
            let Relation::Graph { graph, .. } = &s.relation else {
                return Err("quant recipe kind".into());
            };
            if graph.nodes.len() != 9 * count + 10 || s.outputs.len() != count + 1 {
                return Err("quant public node geometry changed".into());
            }
            let group = if weights { 0 } else { row };
            let groups = if weights { 1 } else { rows };
            for (name, local) in [
                ("amax", 6 * count + 3),
                ("scale-rne32", 6 * count + 4),
                ("scale-floored", 6 * count + 7),
            ] {
                map.at(
                    &format!("{role}.{name}"),
                    &[groups],
                    "f32",
                    group,
                    s.node_cells[local],
                )?;
            }
            for j in 0..count {
                let index = if weights { j } else { row * cols + j };
                for (name, node) in [
                    ("source", s.inputs[j]),
                    ("scale", s.outputs[0]),
                    ("normalized-rne32", s.node_cells[6 * count + 10 + 3 * j]),
                    ("normalized", s.node_cells[6 * count + 11 + 3 * j]),
                    ("expanded", s.outputs[j + 1]),
                ] {
                    map.at(&format!("{role}.{name}"), &[rows, cols], "f32", index, node)?;
                }
            }
            continue;
        }
        if let Some(row) = s.label.strip_prefix("dW.cached-X-dequant.") {
            let row = row.parse::<usize>().map_err(|_| "saved row")?;
            for j in 0..k {
                map.at(
                    &format!("{b}.saved-input.rne32"),
                    &[m, k],
                    "f32",
                    row * k + j,
                    s.node_cells[k + 1 + 2 * j],
                )?;
                map.at(
                    &format!("{b}.saved-input"),
                    &[m, k],
                    "f32",
                    row * k + j,
                    s.outputs[j],
                )?;
            }
            continue;
        }
        for (label, role, r, c, contraction, bf16) in [
            ("forward", f.clone(), m, n, k, true),
            ("dX", format!("{b}.dx"), m, k, n, true),
            ("dW", format!("{b}.dw"), n, k, m, false),
        ] {
            if s.label.starts_with(&format!("{label}.dot.")) {
                let (i, j) = pair(&s.label, &format!("{label}.dot."))?;
                for z in 0..contraction {
                    map.at(
                        &format!("{role}.lhs-e4-expanded"),
                        &[r, contraction],
                        "f32",
                        i * contraction + z,
                        s.inputs[z],
                    )?;
                    map.at(
                        &format!("{role}.rhs-e4-expanded"),
                        &[c, contraction],
                        "f32",
                        j * contraction + z,
                        s.inputs[contraction + z],
                    )?;
                }
                map.at(
                    &format!("{role}.raw-dot-rne32"),
                    &[r, c],
                    "f32",
                    i * c + j,
                    s.outputs[0],
                )?;
            } else if s.label.starts_with(&format!("{label}.epilogue.")) {
                let (i, j) = pair(&s.label, &format!("{label}.epilogue."))?;
                let Relation::Graph { graph, .. } = &s.relation else {
                    return Err("epilogue recipe".into());
                };
                if graph.nodes.len() != if bf16 { 12 } else { 10 } {
                    return Err("epilogue public geometry changed".into());
                }
                for (name, node) in [
                    ("lhs-scaled.rne32", 4),
                    ("lhs-scaled", 5),
                    ("rhs-scaled.rne32", 6),
                    ("rhs-scaled", 7),
                    ("accumulator.rne32", 8),
                    ("accumulator", 9),
                ] {
                    map.at(
                        &format!("{role}.{name}"),
                        &[r, c],
                        "f32",
                        i * c + j,
                        s.node_cells[node],
                    )?;
                }
                if bf16 {
                    let outrole = if label == "forward" {
                        format!("{f}.output-bf16")
                    } else {
                        format!("{b}.dx.output-bf16")
                    };
                    map.at(&outrole, &[r, c], "bf16", i * c + j, s.outputs[0])?;
                }
            }
        }
    }
    let claimed_roles = map
        .coverage
        .iter()
        .filter(|(role, covered)| {
            es.iter()
                .find(|e| &e.role == *role)
                .is_some_and(|e| e.count == covered.len())
        })
        .map(|(r, _)| r.clone())
        .collect::<Vec<_>>();
    let unclaimed_roles = es
        .iter()
        .filter(|e| {
            e.role.starts_with(&format!("projection-{p}.")) && !claimed_roles.contains(&e.role)
        })
        .map(|e| e.role.clone())
        .collect::<Vec<_>>();
    let authority = json!({"scope":"online-E4-projection-numeric-component","expected_sha256":sha(&canonical(expected)?),"registered_binding":binding,"forward_replay_policy":"same-original-raw-sources-and-same-computed-forward-stage-cells-v1","claimed_roles":claimed_roles,"unclaimed_roles":unclaimed_roles,"raw-code-and-i64-limb-capture-bridge-verified":false,"all_trace_verified":false,"whole_training_verified":false});
    let controls = vec![0; projection.source_words];
    let statement = Statement::new_projection_streaming(
        projection,
        originals,
        map.anchors,
        &controls,
        authority,
        limits,
    )?;
    Ok(BoundProjection {
        statement,
        claimed_roles,
        unclaimed_roles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // Synthetic layout metadata, NOT a PCS proof or authenticated trace.
    fn entry(role: &str, offset: usize) -> super::super::super::Entry {
        super::super::super::Entry {
            role: role.into(),
            dtype: "f32".into(),
            encoding: "raw-u32".into(),
            shape: vec![1],
            offset,
            count: 1,
        }
    }
    #[test]
    fn replay_sources_and_results_anchor_same_used_graph_cell() {
        let es = vec![
            entry("projection-0.forward.input", 0),
            entry("projection-0.forward-remat.input", 1),
        ];
        let mut m = Mapper {
            entries: &es,
            anchors: vec![],
            seen: BTreeSet::new(),
            coverage: BTreeMap::new(),
            forward_replay: Some((
                "projection-0.forward.".into(),
                "projection-0.forward-remat.".into(),
            )),
        };
        m.at("projection-0.forward.input", &[1], "f32", 0, 7)
            .unwrap();
        assert_eq!(m.anchors.len(), 2);
        assert!(m.anchors.iter().all(|a| a.node == 7));
        assert_eq!(
            m.anchors.iter().map(|a| a.index).collect::<Vec<_>>(),
            vec![24, 25]
        );
        assert_eq!(m.coverage.len(), 2);
    }
    #[test]
    fn missing_or_misoriented_replay_refuses() {
        let es = vec![entry("projection-0.forward.input", 0)];
        let mut m = Mapper {
            entries: &es,
            anchors: vec![],
            seen: BTreeSet::new(),
            coverage: BTreeMap::new(),
            forward_replay: Some((
                "projection-0.forward.".into(),
                "projection-0.forward-remat.".into(),
            )),
        };
        assert!(
            m.at("projection-0.forward.input", &[1], "f32", 0, 7)
                .is_err()
        );
        let mut es = vec![
            entry("projection-0.forward.input", 0),
            entry("projection-0.forward-remat.input", 1),
        ];
        es[1].shape = vec![1, 1];
        let mut m = Mapper {
            entries: &es,
            anchors: vec![],
            seen: BTreeSet::new(),
            coverage: BTreeMap::new(),
            forward_replay: Some((
                "projection-0.forward.".into(),
                "projection-0.forward-remat.".into(),
            )),
        };
        assert!(
            m.at("projection-0.forward.input", &[1], "f32", 0, 7)
                .is_err()
        );
    }
}
