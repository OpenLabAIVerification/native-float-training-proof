//! ONE global inventory/view forest for an exact verifier-owned component list.
//! Components can be Graph, hybrid projection or approved raw-u32 machines.
//! Repeated physical state roots (step1 out==step2 in) are deduplicated without
//! recommitting. Generic bundle acceptance NEVER claims complete training;
//! the registered top-level builder must additionally close its required full
//! primitive/source/state/code/diagnostic inventory.
use super::machine::ApprovedMachine;
use super::*;
use crate::private_training::{arithmetic::Circuit, deepseek_trace_binding::planner::Part};
use std::sync::Arc;
pub const POLICY:&[u8]=b"deepseek-exact-global-recipe-bundle-v1;verifier-owned-ordered-required-componentIDs;all-original-roots-deduplicated;all-componentcells-andanchors;one-global-viewforest;strictcomplete-eventEOF;generic-fulltraining-acceptance-false\0";
pub(super) const PRIVATE_TRAINING_ASSEMBLY: &str = "verifier-owned-private126-training-2tib-v1";
pub(super) const PRIVATE_TRAINING_NODE_CAP: usize = 1 << 21;
#[derive(Clone)]
struct Component {
    statement: Statement,
    map: Vec<usize>,
    input_start: usize,
}
struct BundleMachine {
    identity: Value,
    plan: Plan,
    components: Vec<Component>,
    packets: Vec<(usize, usize)>,
}
impl ApprovedMachine for BundleMachine {
    fn identity(&self) -> Result<Value, String> {
        Ok(self.identity.clone())
    }
    fn plan(&self) -> Result<Plan, String> {
        Ok(self.plan.clone())
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok(self
            .components
            .iter()
            .flat_map(|c| {
                c.statement.controls[..c.statement.graph.input_len]
                    .iter()
                    .copied()
            })
            .collect())
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        if input.len() != self.plan.inputs {
            return Err("bundle private source inventory".into());
        }
        let mut out = input.to_vec();
        for c in &self.components {
            let n = c.statement.graph.input_len;
            let values = c
                .statement
                .evaluate_inputs(&input[c.input_start..c.input_start + n])?;
            if values.len() != c.map.len() {
                return Err("bundle component cell census".into());
            }
            out.extend_from_slice(&values[n..]);
        }
        if out.len() != self.plan.nodes {
            return Err("bundle complete cell census".into());
        }
        Ok(out)
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if cells.len() != self.plan.nodes {
            return Err("bundle fullcell witness".into());
        }
        let &(component, local) = self.packets.get(part).ok_or("bundle packet")?;
        let c = &self.components[component];
        let values = c.map.iter().map(|&i| cells[i]).collect::<Vec<_>>();
        c.statement.compile_packet(local, &values)
    }
}
impl Statement {
    /// `required` comes from the registered verifier's fixed profile, not a proof
    /// header or producer flag. Exact order, uniqueness and every anchor are bound.
    pub fn new_bundle_streaming(
        required: &[String],
        components: Vec<(String, Statement)>,
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        Self::build_bundle(required, components, binding, limits, false)
    }
    /// Only the verifier-owned fixed training factory uses this larger child
    /// inventory. Historical generic bundles retain their64-child admission
    /// and EXACT identity bytes. No proof parser calls either constructor.
    pub(crate) fn new_training_bundle_streaming(
        required: &[String],
        components: Vec<(String, Statement)>,
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        if required.len() != 119 {
            return Err("fixed119 training component census".into());
        }
        Self::build_bundle(required, components, binding, limits, true)
    }
    /// The private verifier factory has exactly126 required components. Its
    /// dedicated node budget does not change generic or historical119 profiles.
    pub(crate) fn new_private_training_bundle_streaming(
        required: &[String],
        components: Vec<(String, Statement)>,
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        if required.len() != 126 {
            return Err("private126 training component census".into());
        }
        Self::build_bundle(required, components, binding, limits, true)
    }
    fn build_bundle(
        required: &[String],
        components: Vec<(String, Statement)>,
        binding: Value,
        limits: streaming::Limits,
        training: bool,
    ) -> Result<Self, String> {
        let private_training = training && required.len() == 126;
        let node_cap = if private_training {
            PRIVATE_TRAINING_NODE_CAP
        } else {
            crate::private_training::fp32_graph::MAX_GRAPH_NODES
        };
        if required.is_empty()
            || required.len() > if training { 128 } else { 64 }
            || components.len() != required.len()
            || components.iter().map(|(id, _)| id).ne(required.iter())
            || required.iter().collect::<BTreeSet<_>>().len() != required.len()
            || required.iter().any(|id| id.is_empty() || id.len() > 128)
        {
            return Err("exact approved bundle component inventory".into());
        }
        let cells = components.iter().try_fold(0usize, |n, (_, c)| {
            n.checked_add(c.graph.nodes.len())
                .ok_or("bundle node census")
        })?;
        let packets = components
            .iter()
            .map(|(_, c)| c.plan.parts.len())
            .sum::<usize>();
        let anchors = components
            .iter()
            .map(|(_, c)| c.anchors.len())
            .sum::<usize>();
        if cells >= node_cap
            || packets > 65536
            || anchors > 1 << 20
        {
            return Err("bundle public cell/packet/anchor admission".into());
        }
        let mut originals = Vec::<Origin>::new();
        let mut root_index = BTreeMap::<[u8; 32], usize>::new();
        let mut source_count = 0usize;
        for (_, c) in &components {
            c.validate()?;
            source_count = source_count
                .checked_add(c.graph.input_len)
                .filter(|&n| n <= node_cap)
                .ok_or("bundle source cap")?;
        }
        let mut cells = source_count;
        let mut source_at = 0;
        let mut built = Vec::new();
        let mut parts = Vec::new();
        let mut packets = Vec::new();
        let mut anchors = Vec::new();
        let mut outputs = Vec::new();
        let mut bindings = Vec::new();
        for (component, (id, c)) in components.into_iter().enumerate() {
            let mut origins = Vec::new();
            for o in &c.originals {
                let digest = o.root.commitment.root;
                let at = if let Some(&at) = root_index.get(&digest) {
                    let old = &originals[at];
                    if old.root.variables != o.root.variables
                        || old.root.commitment.hide != o.root.commitment.hide
                        || old.prefix != o.prefix
                    {
                        return Err("bundle physical-root role/geometry/prefix conflict".into());
                    }
                    at
                } else {
                    let at = originals.len();
                    if at >= 64 {
                        return Err("bundle original allocation cap".into());
                    }
                    let mut o = o.clone();
                    o.label = format!("bundle-original-{at}:{}", o.label);
                    originals.push(o);
                    root_index.insert(digest, at);
                    at
                };
                origins.push(at);
            }
            let input_start = source_at;
            let mut map = (source_at..source_at + c.graph.input_len).collect::<Vec<_>>();
            source_at += c.graph.input_len;
            for _ in c.graph.input_len..c.graph.nodes.len() {
                map.push(cells);
                cells = cells
                    .checked_add(1)
                    .filter(|&n| n < node_cap)
                    .ok_or("bundle cell cap")?;
            }
            for (local, p) in c.plan.parts.iter().enumerate() {
                parts.push(Part {
                    first: map[p.first],
                    end: map[p.end - 1] + 1,
                    sources: p.sources.iter().map(|&i| map[i]).collect(),
                    ports: p.ports.iter().map(|&i| map[i]).collect(),
                    estimated: p.estimated,
                });
                packets.push((component, local));
            }
            for a in &c.anchors {
                anchors.push(Anchor {
                    id: format!("{id}/{}", a.id),
                    node: map[a.node],
                    origin: origins[a.origin],
                    index: a.index,
                });
            }
            outputs.extend(c.graph.outputs.iter().map(|&i| map[i]));
            bindings.push(
                json!({"component":id,"statement_sha256":sha(&canonical(&c.public_json()?)?)}),
            );
            built.push(Component {
                statement: c,
                map,
                input_start,
            });
        }
        let mut identity = json!({"schema":"deepseek-fixed-recipe-bundle-v1","policy_sha256":sha(POLICY),"view_policy":"rolling-two-child-v1","required_components":required,"component_bindings":bindings});
        if training {
            identity["assembly_policy"] = json!(if private_training {
                PRIVATE_TRAINING_ASSEMBLY
            } else {
                "verifier-owned-fixed119-training-2tib-v1"
            });
        }
        let plan = Plan {
            graph_sha256: sha(&canonical(&identity)?),
            policy_sha256: sha(POLICY),
            inputs: source_count,
            nodes: cells,
            outputs,
            parts,
        };
        let machine = Arc::new(BundleMachine {
            identity: identity.clone(),
            plan,
            components: built,
            packets,
        });
        let binding = json!({"scope":"exact-approved-component-bundle","bundle_manifest":identity,"registered_binding":binding,"whole_training_verified":false,"all_trace_verified":false});
        Self::build_machine_streaming(machine, originals, anchors, binding, limits, training)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hash_pcs::LigeroCommitment, private_training::fp32_graph::Op};
    #[test]
    fn training_child_count_does_not_relax_historical_admission() {
        let ids = (0..119).map(|i| format!("case{i}")).collect::<Vec<_>>();
        let limits = streaming::Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        };
        let err = Statement::new_training_bundle_streaming(
            &ids[..118],
            Vec::new(),
            json!({}),
            limits.clone(),
        )
        .err()
        .unwrap();
        assert_eq!(err, "fixed119 training component census");
        let err = Statement::new_bundle_streaming(&ids, Vec::new(), json!({}), limits)
            .err()
            .unwrap();
        assert_eq!(err, "exact approved bundle component inventory");
    }
    #[test]
    fn two_tib_is_training_only_and_has_an_exact_upper_boundary() {
        let ids = (0..119)
            .map(|i| format!("SYNTHETIC-case{i}"))
            .collect::<Vec<_>>();
        let children = ids
            .iter()
            .map(|id| (id.clone(), component(id)))
            .collect::<Vec<_>>();
        let limits = streaming::Limits {
            max_total_bytes: 1u64 << 41,
            max_events: 1 << 20,
        };
        let trained = Statement::new_training_bundle_streaming(
            &ids,
            children.clone(),
            json!({"SYNTHETIC":true}),
            limits.clone(),
        )
        .unwrap();
        assert_eq!(
            trained.public_json().unwrap()["aggregate_profile"],
            "fixed119-training-2tib-v1"
        );
        let mut above = limits.clone();
        above.max_total_bytes += 1;
        assert!(
            Statement::new_training_bundle_streaming(&ids, children, json!({}), above).is_err()
        );
        let generic_ids = vec!["generic".to_owned()];
        assert!(
            Statement::new_bundle_streaming(
                &generic_ids,
                vec![("generic".into(), component("generic"))],
                json!({}),
                limits
            )
            .is_err()
        );
        let mut reset = trained;
        reset.training_aggregate = false;
        assert!(reset.validate().is_err());
    }
    fn component(label: &str) -> Statement {
        let mut g = Graph::new(1);
        let out = g.operation(Op::Add, 0, Some(0), None);
        g.outputs = vec![out];
        let original = Origin {
            root: Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([120; 32], true),
            },
            prefix: Vec::new(),
            label: "SYNTHETIC-shared-original".into(),
        };
        Statement::new_streaming(
            &g,
            vec![original],
            vec![
                Anchor {
                    id: "source".into(),
                    node: 0,
                    origin: 0,
                    index: 0,
                },
                Anchor {
                    id: "claim".into(),
                    node: out,
                    origin: 0,
                    index: 1,
                },
            ],
            &[0],
            json!({"scope":label}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 64,
            },
        )
        .unwrap()
    }
    #[test]
    fn exact_bundle_inventory_and_original_dedup() {
        let ids: Vec<String> = vec!["first".into(), "second".into()];
        let components = vec![
            (ids[0].clone(), component("first")),
            (ids[1].clone(), component("second")),
        ];
        assert!(
            Statement::new_bundle_streaming(
                &ids,
                components[..1].to_vec(),
                json!({}),
                streaming::Limits {
                    max_total_bytes: 1 << 30,
                    max_events: 64
                }
            )
            .is_err()
        );
        let bundle = Statement::new_bundle_streaming(
            &ids,
            components,
            json!({"scope":"SYNTHETIC-metadata-only"}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 64,
            },
        )
        .unwrap();
        assert_eq!(bundle.originals.len(), 1);
        assert!(bundle.rolling_views().unwrap());
        assert!(bundle.is_machine());
        assert_eq!(bundle.plan.parts.len(), 3);
        bundle.validate().unwrap();
        let pre = streaming::admit(
            &bundle,
            &bundle.schedule().unwrap(),
            bundle.streaming.as_ref().unwrap(),
        )
        .unwrap();
        assert!(pre.events > 3);
        let values = bundle
            .evaluate_inputs(&[2f32.to_bits(), 3f32.to_bits()])
            .unwrap();
        for p in 0..bundle.plan.parts.len() {
            let (c, w) = bundle.compile_packet(p, &values).unwrap();
            c.check().unwrap();
            assert_eq!(w.len(), bundle.plan.parts[p].ports.len());
        }
        let mut bad = bundle.clone();
        bad.plan.parts[0].ports.pop();
        assert!(bad.validate().is_err());
    }
    #[test]
    fn rolling_tree_is_bounded_and_original_path_constant_time() {
        for n in [1, 2, 3, 4, 17, 792, 65536] {
            let plan =
                crate::private_training::deepseek_trace_binding::planner::view_chain(n).unwrap();
            assert_eq!(plan.len(), 2 * n - 1);
            assert_eq!(plan.iter().filter(|p| p.consumer.is_some()).count(), n);
            assert!(plan.iter().all(|p| p.children.len() <= 2));
            let root = Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([121; 32], true),
            };
            let mut v = views::Verifier::new_rolling(b"SYNTHETIC", 0, root, n).unwrap();
            for k in [0, n - 1] {
                v.next = k;
                assert!(v.path(k).unwrap().len() <= 2);
            }
        }
    }
    #[test]
    fn private126_is_dedicated_and_does_not_reset_historical_or_generic_profiles() {
        let ids=(0..126).map(|i|format!("SYNTHETIC-private{i}")).collect::<Vec<_>>();
        let children=ids.iter().map(|id|(id.clone(),component(id))).collect::<Vec<_>>();
        let limits=streaming::Limits{max_total_bytes:1u64<<41,max_events:1<<20};
        let s=Statement::new_private_training_bundle_streaming(&ids,children.clone(),json!({"SYNTHETIC":true}),limits.clone()).unwrap();
        assert_eq!(s.public_json().unwrap()["aggregate_profile"],"private126-training-2tib-v1");
        s.validate().unwrap();
        assert!(Statement::new_bundle_streaming(&ids,children.clone(),json!({}),limits.clone()).is_err());
        assert!(Statement::new_training_bundle_streaming(&ids,children.clone(),json!({}),limits.clone()).is_err());
        assert!(Statement::new_private_training_bundle_streaming(&ids[..125],children[..125].to_vec(),json!({}),limits.clone()).is_err());
        let mut above=limits;above.max_total_bytes+=1;
        assert!(Statement::new_private_training_bundle_streaming(&ids,children,json!({}),above).is_err());
        let mut reset=s;reset.training_aggregate=false;assert!(reset.validate().is_err());
    }

}

#[cfg(test)]
mod adversarial;
