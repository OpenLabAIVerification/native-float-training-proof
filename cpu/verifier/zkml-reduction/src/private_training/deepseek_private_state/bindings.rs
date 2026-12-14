//! Only an independently accepted, immutable registration history can mint
//! state statements. Selectors, machines and optimizer DAG are verifier-owned.
use super::{
    machine::{StateMachine, StorageKind},
    optimizer, *,
};
use crate::private_training::{
    deepseek_native_s8::trace,
    deepseek_private_registration::{AcceptedRun, GivenRoot},
    deepseek_state_rules::{
        Storage,
        machine::{RngSplit, StorageGuards},
    },
    deepseek_trace_binding::{
        self as binding, Origin,
        coordinator::{Anchor, Statement, machine::ApprovedMachine, streaming},
    },
    fp32_graph::{Node, Op},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub struct PrivateStateBindings<'a> {
    run: &'a AcceptedRun,
    entries: BTreeMap<String, binding::Entry>,
}
impl<'a> PrivateStateBindings<'a> {
    pub fn from_accepted(run: &'a AcceptedRun) -> Result<Self, String> {
        if run.snapshots().len() != 3
            || run.traces().len() != 2
            || run.batches().len() != 2
            || binding::sha(&binding::canonical(run.trace_layout())?) != trace::LAYOUT_SHA256
        {
            return Err("fixed private state history/layout".into());
        }
        let (es, total) = binding::entries(run.trace_layout())?;
        if total != 152646 || es.len() != 1949 {
            return Err("fixed private state trace census".into());
        }
        let mut entries = BTreeMap::new();
        for (raw, e) in run.trace_layout()["entries"]
            .as_array()
            .ok_or("private trace entries")?
            .iter()
            .zip(es)
        {
            let sid = raw["semantic_id"]
                .as_str()
                .ok_or("private semantic ID")?
                .to_owned();
            if entries.insert(sid, e).is_some() {
                return Err("duplicate private state semantic ID".into());
            }
        }
        for snapshot in run.snapshots() {
            if snapshot.len() != 7 || STATE_NAMES.iter().any(|n| !snapshot.contains_key(*n)) {
                return Err("private state snapshot roles".into());
            }
        }
        Ok(Self { run, entries })
    }
    pub fn required_ids(&self) -> Vec<String> {
        [
            "private-state.initialization",
            "private-state.initial-moments-zero",
            "private-state.initial-masters-finite",
            "private-state.rng.step1",
            "private-state.rng.step2",
            "private-state.counters.step1",
            "private-state.counters.step2",
            "private-state.lr.step1",
            "private-state.lr.step2",
            "private-state.copies.step1",
            "private-state.copies.step2",
            "private-state.storage.step1",
            "private-state.storage.step2",
        ]
        .map(str::to_owned)
        .to_vec()
    }
    pub fn context(&self, id: &str) -> Value {
        json!({"schema":"tiny792-private-state-binding-v1","policy_sha256":binding::sha(POLICY),"component":id,"run_id":self.run.run_id(),"registration_digest":self.run.registration_digest(),"record_digests":self.run.record_digests(),"layout_sha256":trace::LAYOUT_SHA256,"whole_training_verified":false,"zero_knowledge_established":false})
    }
    pub fn statement(&self, id: &str, limits: streaming::Limits) -> Result<Statement, String> {
        let mut m = Mapper::new(self);
        let machine: Arc<dyn ApprovedMachine>;
        match id {
            "private-state.initialization" => {
                machine = Arc::new(StateMachine::Initialization);
                for i in 0..64 {
                    m.object(i, self.run.recipe(), i, "recipe-init")?;
                }
                for i in 0..2 {
                    m.state(64 + i, 0, "rng", i)?;
                }
                for i in 0..3 {
                    m.state(66 + i, 0, "counters", i)?;
                }
                m.state(69, 0, "lr", 0)?;
            }
            "private-state.initial-moments-zero" => {
                machine = Arc::new(StateMachine::storage(vec![
                    StorageKind::PositiveZero;
                    1584
                ])?);
                for (block, name, sid) in [(0, "m", "root/input0014"), (1, "v", "root/input0015")] {
                    for i in 0..792 {
                        let node = block * 792 + i;
                        m.state(node, 0, name, i)?;
                        m.trace(node, 0, sid, "f32", 792, i, "initial-moment")?;
                    }
                }
            }
            "private-state.initial-masters-finite" => {
                machine = Arc::new(StateMachine::storage(vec![StorageKind::Finite32; 792])?);
                for i in 0..792 {
                    m.state(i, 0, "masters", i)?;
                }
            }
            "private-state.rng.step1" | "private-state.rng.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(RngSplit);
                for i in 0..2 {
                    m.state(i, step, "rng", i)?;
                    m.trace(i, step, "root/input0019", "u32", 2, i, "rng-input")?;
                    m.trace(
                        i,
                        step,
                        "root/e0000:random_wrap/out0",
                        "u32",
                        2,
                        i,
                        "rng-wrap",
                    )?;
                }
                for i in 0..4 {
                    for sid in [
                        "root/e0001:random_split/out0",
                        "root/e0002:random_unwrap/out0",
                    ] {
                        m.trace(2 + i, step, sid, "u32", 4, i, "rng-split")?;
                    }
                }
                for i in 0..2 {
                    m.trace(
                        2 + i,
                        step,
                        "root/e0003:unstack/out0",
                        "u32",
                        2,
                        i,
                        "loss-key",
                    )?;
                    m.trace(
                        4 + i,
                        step,
                        "root/e0003:unstack/out1",
                        "u32",
                        2,
                        i,
                        "next-key",
                    )?;
                    m.state(4 + i, step + 1, "rng", i)?;
                }
            }
            "private-state.counters.step1" | "private-state.counters.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(StateMachine::CounterIncrement);
                for i in 0..3 {
                    m.state(i, step, "counters", i)?;
                    m.trace(i, step, "root/input0016", "i32", 3, i, "counter-in")?;
                    m.state(3 + i, step + 1, "counters", i)?;
                    m.trace(
                        3 + i,
                        step,
                        "root/e0209:add/out0",
                        "i32",
                        3,
                        i,
                        "counter-out",
                    )?;
                }
            }
            "private-state.lr.step1" | "private-state.lr.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(StateMachine::LearningRateCopy);
                m.object(0, self.run.recipe(), LR_OFFSET, "original-recipe-lr")?;
                m.state(0, step, "lr", 0)?;
                m.trace(0, step, "root/input0020", "f32", 1, 0, "runtime-lr")?;
                m.state(1, step + 1, "lr", 0)?;
            }
            "private-state.copies.step1" | "private-state.copies.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(StateMachine::storage(vec![StorageKind::Raw32; 4752])?);
                for (version, snapshot) in [(0, step), (1, step + 1)] {
                    for (block, name) in ["masters", "m", "v"].into_iter().enumerate() {
                        for i in 0..792 {
                            m.state((version * 3 + block) * 792 + i, snapshot, name, i)?;
                        }
                    }
                }
                let counts = [64, 64, 64, 64, 128, 128, 128, 8, 8, 8, 64, 64];
                let returned = [
                    "root/e0187:reshape/out0",
                    "root/e0189:reshape/out0",
                    "root/e0191:reshape/out0",
                    "root/e0193:reshape/out0",
                    "root/e0195:reshape/out0",
                    "root/e0197:reshape/out0",
                    "root/e0199:reshape/out0",
                    "root/e0201:reshape/out0",
                    "root/e0203:reshape/out0",
                    "root/e0204:slice/out0",
                    "root/e0206:reshape/out0",
                    "root/e0208:reshape/out0",
                ];
                let mut at = 0;
                for (leaf, &count) in counts.iter().enumerate() {
                    let sid = format!("root/input{:04}", leaf + 2);
                    for i in 0..count {
                        m.trace(at + i, step, &sid, "f32", count, i, "master-input")?;
                        m.trace(
                            2376 + at + i,
                            step,
                            returned[leaf],
                            "f32",
                            count,
                            i,
                            "master-return",
                        )?;
                    }
                    at += count;
                }
                if at != 792 {
                    return Err("private master leaf census".into());
                }
                for (block, sid) in [(1, "root/input0014"), (2, "root/input0015")] {
                    for i in 0..792 {
                        m.trace(block * 792 + i, step, sid, "f32", 792, i, "moment-input")?;
                    }
                }
                for (block, sid) in [
                    (0, "root/e0185:pure_callback/out0"),
                    (1, "root/e0185:pure_callback/out1"),
                    (2, "root/e0185:pure_callback/out2"),
                ] {
                    for i in 0..792 {
                        m.trace(
                            (3 + block) * 792 + i,
                            step,
                            sid,
                            "f32",
                            792,
                            i,
                            "optimizer-return",
                        )?;
                    }
                }
            }
            "private-state.storage.step1" | "private-state.storage.step2" => {
                let step = usize::from(id.ends_with('2'));
                let mut types = vec![Storage::Raw32; 152646];
                for (sid, e) in &self.entries {
                    let kind = match e.dtype.as_str() {
                        "f32" | "u32" | "i32" => Storage::Raw32,
                        "bf16" => Storage::Bf16Expanded,
                        "bool" => Storage::Boolean,
                        "u8" => Storage::Byte,
                        _ => return Err("private trace storage type".into()),
                    };
                    for i in 0..e.count {
                        types[e.offset + i] = kind;
                        m.trace(
                            e.offset + i,
                            step,
                            sid,
                            &e.dtype,
                            e.count,
                            i,
                            "typed-storage",
                        )?;
                    }
                }
                machine = Arc::new(StorageGuards::new(types)?);
            }
            _ => return Err("unapproved private state component".into()),
        }
        Statement::new_machine_streaming(machine, m.origins, m.anchors, self.context(id), limits)
    }
    /// Complete792-coordinate numerical optimizer; intermediate-role coverage
    /// is explicit. Step6 still must close every required native/FP8 interface.
    pub fn optimizer_statement(
        &self,
        step: usize,
        limits: streaming::Limits,
    ) -> Result<BoundOptimizer, String> {
        if step > 1 {
            return Err("private optimizer step".into());
        }
        let mask = (0..792).map(|i| i < 640 || i >= 728).collect::<Vec<_>>();
        let recipe = optimizer::recipe(step, &mask)?;
        let graph = &recipe.graph;
        let n = 792;
        let mut m = Mapper::new(self);
        for (name, start) in [("masters", 0), ("m", 2 * n), ("v", 3 * n)] {
            for i in 0..n {
                m.state(start + i, step, name, i)?;
            }
        }
        for i in 0..3 {
            m.state(4 * n + i, step, "counters", i)?;
            m.trace(
                4 * n + i,
                step,
                "root/input0016",
                "i32",
                3,
                i,
                "optimizer-counter",
            )?;
            m.state(recipe.output.counters[i], step + 1, "counters", i)?;
        }
        m.object(
            4 * n + 3,
            self.run.recipe(),
            LR_OFFSET,
            "optimizer-original-recipe-lr",
        )?;
        m.state(4 * n + 3, step, "lr", 0)?;
        m.state(recipe.output.learning_rate, step + 1, "lr", 0)?;
        m.trace(
            4 * n + 3,
            step,
            "root/input0020",
            "f32",
            1,
            0,
            "optimizer-runtime-lr",
        )?;
        for (role, start) in [
            ("optimizer.source.masters", 0),
            ("optimizer.source.gradients", n),
            ("optimizer.source.moment-m", 2 * n),
            ("optimizer.source.moment-v", 3 * n),
        ] {
            m.tensor(step, role, &(start..start + n).collect::<Vec<_>>())?;
        }
        for (name, nodes) in [
            ("masters", &recipe.output.masters),
            ("m", &recipe.output.m),
            ("v", &recipe.output.v),
        ] {
            for (i, &node) in nodes.iter().enumerate() {
                m.state(node, step + 1, name, i)?;
            }
        }
        for (role, nodes) in [
            ("optimizer.masters.updated", &recipe.output.masters),
            ("optimizer.m.sum", &recipe.output.m),
            ("optimizer.v.sum", &recipe.output.v),
            ("optimizer.updates", &recipe.output.updates),
            ("optimizer.clip.result", &recipe.output.clipped),
        ] {
            m.tensor(step, role, nodes)?;
        }
        m.role(
            recipe.output.norm,
            step,
            "optimizer.norm.sqrt",
            &[],
            "f32",
            0,
        )?;
        let normraw = match graph.nodes[recipe.output.norm] {
            Node::Flush { a } => a,
            _ => return Err("private optimizer norm FTZ".into()),
        };
        m.role(normraw, step, "optimizer.norm.sqrt.rne32", &[], "f32", 0)?;
        let mut acc = graph
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::Operation {
                    op: Op::Fma,
                    a,
                    b: Some(b),
                    c: Some(c),
                } if *a == n && *b == n => Some(*c),
                _ => None,
            })
            .ok_or("private optimizer norm prefix")?;
        m.role(acc, step, "optimizer.norm.fma-prefixes", &[n + 1], "f32", 0)?;
        for i in 0..n {
            let found = graph
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(id, node)| {
                    (*node
                        == Node::Operation {
                            op: Op::Fma,
                            a: n + i,
                            b: Some(n + i),
                            c: Some(acc),
                        })
                    .then_some(id)
                })
                .collect::<Vec<_>>();
            if found.len() != 1
                || graph.nodes.get(found[0] + 1) != Some(&Node::Flush { a: found[0] })
            {
                return Err("private optimizer norm ordered FMA".into());
            }
            acc = found[0] + 1;
            m.role(
                acc,
                step,
                "optimizer.norm.fma-prefixes",
                &[n + 1],
                "f32",
                i + 1,
            )?;
        }
        for i in 0..n {
            let q = match graph.nodes[recipe.output.clipped[i]] {
                Node::Select { when_false, .. } => when_false,
                _ => return Err("private clip selection".into()),
            };
            let raw = match graph.nodes[q] {
                Node::Flush { a } => a,
                _ => return Err("private clip FTZ".into()),
            };
            m.role(q, step, "optimizer.clip.quotient", &[n], "f32", i)?;
            m.role(raw, step, "optimizer.clip.quotient.rne32", &[n], "f32", i)?;
        }
        let claimed_roles = m
            .coverage
            .iter()
            .filter_map(|(role, indices)| {
                self.entries
                    .values()
                    .find(|e| &e.role == role)
                    .filter(|e| indices.len() == e.count)
                    .map(|_| role.clone())
            })
            .collect::<Vec<_>>();
        let unclaimed_roles = self
            .entries
            .values()
            .filter(|e| e.role.starts_with("optimizer.") && !claimed_roles.contains(&e.role))
            .map(|e| e.role.clone())
            .collect::<Vec<_>>();
        let mut context = self.context(&format!("private-optimizer.step{}", step + 1));
        context["optimizer_policy"] = json!(binding::sha(optimizer::POLICY));
        context["claimed_roles"] = json!(claimed_roles);
        context["unclaimed_roles"] = json!(unclaimed_roles);
        context["learning_rate_source"] = json!("original-private-recipe-and-state-roots");
        let statement = Statement::new_streaming(
            graph,
            m.origins,
            m.anchors,
            &optimizer::public_controls(step, n)?,
            context,
            limits,
        )?;
        Ok(BoundOptimizer {
            statement,
            claimed_roles,
            unclaimed_roles,
        })
    }
}
pub struct BoundOptimizer {
    pub statement: Statement,
    pub claimed_roles: Vec<String>,
    pub unclaimed_roles: Vec<String>,
}
struct Mapper<'a, 'b> {
    b: &'a PrivateStateBindings<'b>,
    origins: Vec<Origin>,
    anchors: Vec<Anchor>,
    roots: BTreeMap<[u8; 32], usize>,
    seen: BTreeSet<(usize, usize, usize)>,
    coverage: BTreeMap<String, BTreeSet<usize>>,
}
impl<'a, 'b> Mapper<'a, 'b> {
    fn new(b: &'a PrivateStateBindings<'b>) -> Self {
        Self {
            b,
            origins: Vec::new(),
            anchors: Vec::new(),
            roots: BTreeMap::new(),
            seen: BTreeSet::new(),
            coverage: BTreeMap::new(),
        }
    }
    fn object(
        &mut self,
        node: usize,
        object: &GivenRoot,
        index: usize,
        label: &str,
    ) -> Result<(), String> {
        if index >= binding::PAGE_DATA
            || object.prefix.len() != 24
            || object.message_words != 16384
            || object.root.variables != 15
            || !object.root.commitment.hide
        {
            return Err("private original source geometry".into());
        }
        let origin = if let Some(&i) = self.roots.get(&object.root.commitment.root) {
            i
        } else {
            let i = self.origins.len();
            self.origins.push(Origin {
                root: object.root.clone(),
                prefix: object.prefix.clone(),
                label: object.label.clone(),
            });
            self.roots.insert(object.root.commitment.root, i);
            i
        };
        let physical = 24 + index;
        if self.seen.insert((node, origin, physical)) {
            self.anchors.push(Anchor {
                id: format!("{label}:{}:{index}:node{node}", object.label),
                node,
                origin,
                index: physical,
            });
        }
        Ok(())
    }
    fn state(
        &mut self,
        node: usize,
        snapshot: usize,
        role: &str,
        index: usize,
    ) -> Result<(), String> {
        let which = STATE_NAMES
            .iter()
            .position(|n| *n == role)
            .ok_or("private state role")?;
        if index >= STATE_WORDS[which] {
            return Err("private state semantic selector".into());
        }
        let object = self
            .b
            .run
            .snapshots()
            .get(snapshot)
            .and_then(|s| s.get(role))
            .ok_or("accepted private state snapshot")?;
        self.object(node, object, index, "state")
    }
    fn trace(
        &mut self,
        node: usize,
        step: usize,
        sid: &str,
        dtype: &str,
        count: usize,
        index: usize,
        label: &str,
    ) -> Result<(), String> {
        let e = self
            .b
            .entries
            .get(sid)
            .ok_or("fixed private state trace selector")?;
        if e.dtype != dtype || e.count != count || index >= count {
            return Err("fixed private state trace shape".into());
        }
        let logical = e.offset + index;
        let object = self
            .b
            .run
            .traces()
            .get(step)
            .and_then(|t| t.get(logical / binding::PAGE_DATA))
            .ok_or("accepted private trace page")?;
        self.object(node, object, logical % binding::PAGE_DATA, label)
    }
    fn role(
        &mut self,
        node: usize,
        step: usize,
        role: &str,
        shape: &[usize],
        dtype: &str,
        index: usize,
    ) -> Result<(), String> {
        let es = self
            .b
            .entries
            .iter()
            .filter(|(_, e)| e.role == role)
            .collect::<Vec<_>>();
        if es.len() != 1 || es[0].1.shape != shape || es[0].1.dtype != dtype {
            return Err("fixed private optimizer role".into());
        }
        let sid = es[0].0.clone();
        let count = es[0].1.count;
        self.trace(node, step, &sid, dtype, count, index, "optimizer")?;
        self.coverage.entry(role.into()).or_default().insert(index);
        Ok(())
    }
    fn tensor(&mut self, step: usize, role: &str, nodes: &[usize]) -> Result<(), String> {
        for (i, &node) in nodes.iter().enumerate() {
            self.role(node, step, role, &[nodes.len()], "f32", i)?;
        }
        Ok(())
    }
}
