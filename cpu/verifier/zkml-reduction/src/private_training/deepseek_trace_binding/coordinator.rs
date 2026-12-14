//! Reusable bounded-Graph producer/verifier protocol. The expected Graph and
//! exact anchor inventory are VERIFIER-OWNED typed inputs, never payload fields.
//! Every declared original trace intermediate can be an anchor, not only IO.
//! Complete execution proves this Graph only; it cannot accept a transformer
//! step without an independently approved complete primitive/anchor inventory.
use super::{
    Origin, canonical, options,
    planner::Plan,
    root_json, sha,
    views::{self, Expansion},
};
use crate::{
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    goldilocks::{Goldilocks2 as E, challenge_goldilocks2, eq_weights},
    private_training::{
        argument,
        fp32_graph::{Graph, Node},
        tiny_transformer_package::{self as package, codec::ArgumentPacket},
    },
    transcript::Transcript,
};
use ark_ff::Zero;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub mod bundle;
pub mod codec;
pub mod machine;
pub mod optimizer_bindings;
pub mod projection_bindings;
pub mod projection_recipe;
pub mod stream_io;
pub mod streaming;
pub const ROW: usize = 1 << 14;
pub const MAX_ANCHORS: usize = 32;
pub const MAX_ORIGINALS: usize = 8;
pub const MAX_ARITHMETIC_PACKETS: usize = 2;
pub const MAX_SCRATCH_PAGES: usize = 2;
pub const MAX_VIEW_EXPANSIONS: usize = 4;
pub const MAX_EVENTS: usize = 8;
pub const MAX_ZERO_RESPONSES: usize = 32;
pub const MAX_ESTIMATED_ROWS: usize = 1 << 20;
fn admit_schedule(schedule: &Schedule) -> Result<(), String> {
    if schedule.anchor_batches.len() > 2
        || schedule.arithmetic_pools.len() > MAX_ARITHMETIC_PACKETS
        || schedule.consumers.iter().any(|&n| n > 4)
    {
        return Err("bounded coordinator schedule admission".into());
    }
    let expansions = schedule.consumers.iter().filter(|&&n| n > 1).count();
    let responses = schedule
        .consumers
        .iter()
        .filter(|&&n| n > 1)
        .map(|&n| n + 1)
        .sum::<usize>()
        + schedule
            .anchor_batches
            .iter()
            .map(|b| b.pools.len())
            .sum::<usize>()
        + schedule
            .arithmetic_pools
            .iter()
            .map(|p| p.len() + 1)
            .sum::<usize>();
    if expansions > MAX_VIEW_EXPANSIONS
        || expansions + schedule.anchor_batches.len() + schedule.arithmetic_pools.len() > MAX_EVENTS
        || responses > MAX_ZERO_RESPONSES
    {
        return Err("bounded coordinator proof-event/response admission".into());
    }
    Ok(())
}
pub const POLICY:&[u8]=b"deepseek-approved-graph-trace-coordinator-v1;verifier-owned-graph-and-all-anchor-inventory;append-raw-one-constant;canonical-conservative-packets;original-anchors-before-arithmetic;fourway-lazy-view-trees;all-roots-before-local-FS;zero-claim-joins;actual-global-native-counts;strict-event-EOF;no-fulltraining-acceptance\0";
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Anchor {
    pub id: String,
    pub node: usize,
    pub origin: usize,
    pub index: usize,
}
#[derive(Clone)]
pub struct Statement {
    pub graph: Graph,
    pub plan: Plan,
    pub original_graph_digest: String,
    pub originals: Vec<Origin>,
    pub anchors: Vec<Anchor>,
    pub controls: Vec<u32>,
    pub binding: Value,
    pub one: usize,
    pub(crate) streaming: Option<streaming::Limits>,
    pub(crate) training_aggregate: bool,
    pub(crate) hybrid: Option<projection_recipe::Recipe>,
    pub(crate) machine: Option<machine::Recipe>,
}
#[derive(Clone, Debug)]
pub struct Batch {
    pub anchors: Vec<usize>,
    pub pools: Vec<usize>,
}
#[derive(Clone, Debug)]
pub struct Schedule {
    pub anchor_batches: Vec<Batch>,
    pub arithmetic_pools: Vec<Vec<usize>>,
    pub consumers: Vec<usize>,
}
impl Statement {
    pub fn new(
        approved: &Graph,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        public_control_inputs: &[u32],
        binding: Value,
    ) -> Result<Self, String> {
        Self::build(
            approved,
            originals,
            anchors,
            public_control_inputs,
            binding,
            None,
        )
    }
    pub fn new_streaming(
        approved: &Graph,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        public_control_inputs: &[u32],
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        Self::build(
            approved,
            originals,
            anchors,
            public_control_inputs,
            binding,
            Some(limits),
        )
    }
    fn build(
        approved: &Graph,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        public_control_inputs: &[u32],
        binding: Value,
        streaming: Option<streaming::Limits>,
    ) -> Result<Self, String> {
        let large = streaming.is_some();
        if approved.nodes.len() >= crate::private_training::fp32_graph::MAX_GRAPH_NODES
            || (!large
                && (approved.nodes.len() >= MAX_SCRATCH_PAGES * ROW
                    || approved.input_len > MAX_ANCHORS))
        {
            return Err("bounded coordinator graph admission".into());
        }
        approved.validate().map_err(|_| "approved graph")?;
        if originals.is_empty()
            || originals.len() > if large { 64 } else { MAX_ORIGINALS }
            || anchors.len() > if large { 1 << 20 } else { MAX_ANCHORS }
            || public_control_inputs.len() != approved.input_len
        {
            return Err("bounded coordinator anchor/original admission".into());
        }
        canonical(&binding)?;
        let mut graph = approved.clone();
        let one = graph.constant(1);
        let controls = graph
            .eval(public_control_inputs)
            .map_err(|_| "approved public control evaluation")?;
        let plan = Plan::from_approved_graph(&graph)?;
        if plan.parts.is_empty()
            || (!large
                && (plan.parts.len() > MAX_ARITHMETIC_PACKETS
                    || graph.nodes.len() > MAX_SCRATCH_PAGES * ROW
                    || plan
                        .parts
                        .iter()
                        .map(|p| {
                            p.estimated
                                .wires
                                .max(p.estimated.linear)
                                .max(p.estimated.mul)
                                .max(p.estimated.bytes)
                        })
                        .sum::<usize>()
                        > MAX_ESTIMATED_ROWS))
        {
            return Err("bounded coordinator arithmetic-row admission; larger plans require streamed artifact verification".into());
        }
        let mut roots = BTreeSet::new();
        for o in &originals {
            if o.root.variables != 15
                || !o.root.commitment.hide
                || o.prefix.len() > 24
                || !roots.insert(o.root.commitment.root)
            {
                return Err("original root inventory".into());
            }
            pcs::geometry(&o.root).map_err(|_| "original geometry")?;
        }
        let mut ids = BTreeSet::new();
        let mut copies = BTreeSet::new();
        let mut nodes = BTreeSet::new();
        for a in &anchors {
            if a.id.is_empty()
                || a.id.len() > 2048
                || !ids.insert(a.id.clone())
                || !copies.insert((a.node, a.origin, a.index))
                || a.node >= one
                || a.origin >= originals.len()
                || a.index >= ROW
            {
                return Err("anchor inventory".into());
            }
            nodes.insert(a.node);
        }
        if (0..graph.input_len).any(|i| !nodes.contains(&i))
            || approved.outputs.iter().any(|i| !nodes.contains(i))
        {
            return Err("missing required source/output anchor".into());
        }
        // Every input must be decoded by an arithmetic packet; unsupported unused
        // source words do not silently lose the full Graph's finite-input predicate.
        let used = plan
            .parts
            .iter()
            .flat_map(|p| p.sources.iter().copied())
            .collect::<BTreeSet<_>>();
        if (0..graph.input_len).any(|i| !used.contains(&i)) {
            return Err("unconstrained unused source input".into());
        }
        let s = Self {
            graph,
            plan,
            original_graph_digest: approved
                .digest()
                .map_err(|_| "approved graph digest")?
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
            originals,
            anchors,
            controls,
            binding,
            one,
            streaming,
            training_aggregate: false,
            hybrid: None,
            machine: None,
        };
        s.schedule_inner()?;
        Ok(s)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.training_aggregate && self.machine.is_none() {
            return Err("training aggregate requires approved machine".into());
        }
        if self.one + 1 != self.graph.nodes.len()
            || self.graph.nodes.get(self.one) != Some(&Node::Const { bits: 1 })
        {
            return Err("coordinator fixed raw ONE node".into());
        }
        if let Some(r) = &self.machine {
            let rebuilt = Self::build_machine_streaming(
                r.machine.clone(),
                self.originals.clone(),
                self.anchors.clone(),
                self.binding.clone(),
                self.streaming.clone().ok_or("machine requires streaming")?,
                self.training_aggregate,
            )?;
            if self.graph != rebuilt.graph
                || self.plan != rebuilt.plan
                || self.controls != rebuilt.controls
                || self.original_graph_digest != rebuilt.original_graph_digest
            {
                return Err("noncanonical approved machine".into());
            }
            return Ok(());
        }
        if let Some(r) = &self.hybrid {
            let rebuilt = Self::new_projection_streaming(
                r.projection.clone(),
                self.originals.clone(),
                self.anchors.clone(),
                self.controls
                    .get(..self.graph.input_len)
                    .ok_or("hybrid control inputs")?,
                self.binding.clone(),
                self.streaming.clone().ok_or("hybrid requires streaming")?,
            )?;
            if self.graph != rebuilt.graph
                || self.plan != rebuilt.plan
                || self.controls != rebuilt.controls
                || self.original_graph_digest != rebuilt.original_graph_digest
                || r.packets != rebuilt.hybrid.as_ref().unwrap().packets
            {
                return Err("noncanonical hybrid statement".into());
            }
            return Ok(());
        }
        let mut approved = self.graph.clone();
        approved.nodes.pop();
        let rebuilt = Self::build(
            &approved,
            self.originals.clone(),
            self.anchors.clone(),
            self.controls
                .get(..self.graph.input_len)
                .ok_or("control input length")?,
            self.binding.clone(),
            self.streaming.clone(),
        )?;
        if self.graph != rebuilt.graph
            || self.plan != rebuilt.plan
            || self.original_graph_digest != rebuilt.original_graph_digest
            || self.controls != rebuilt.controls
        {
            return Err("noncanonical coordinator statement".into());
        }
        Ok(())
    }
    pub fn rolling_views(&self) -> Result<bool, String> {
        Ok(self
            .machine
            .as_ref()
            .map(|r| r.machine.identity())
            .transpose()?
            .is_some_and(|v| v["view_policy"] == "rolling-two-child-v1"))
    }
    pub fn is_machine(&self) -> bool {
        self.machine.is_some()
    }
    pub fn is_hybrid(&self) -> bool {
        self.hybrid.is_some()
    }
    pub fn is_streaming(&self) -> bool {
        self.streaming.is_some()
    }
    pub fn schedule(&self) -> Result<Schedule, String> {
        self.validate()?;
        self.schedule_inner()
    }
    fn schedule_inner(&self) -> Result<Schedule, String> {
        if self.hybrid.is_none() && self.machine.is_none() {
            self.plan.validate(&self.graph)?;
        }
        let base = self.originals.len();
        let pages = self.graph.nodes.len().div_ceil(ROW);
        let pools = base + pages;
        let private_training = self.training_aggregate && self.machine.as_ref()
            .map(|r| r.machine.identity())
            .transpose()?
            .is_some_and(|i| i["assembly_policy"] == bundle::PRIVATE_TRAINING_ASSEMBLY);
        // 64 original allocations plus128 scratch pages for this dedicated
        // 2^21-cell profile; older/generic profiles keep their128-pool cap.
        let pool_cap = if private_training { 192 } else { 128 };
        if pools > pool_cap {
            return Err("coordinator page pool cap".into());
        }
        let mut anchor_batches = Vec::new();
        let mut current = Vec::new();
        let mut keys = BTreeSet::new();
        for (i, a) in self.anchors.iter().enumerate() {
            let mut candidate = keys.clone();
            candidate.insert(a.origin);
            candidate.insert(base + a.node / ROW);
            if self.originals[a.origin].prefix.iter().any(|&v| v != 0) {
                candidate.insert(base + self.one / ROW);
            }
            if current.len() >= 64 || candidate.len() > 12 {
                anchor_batches.push(Batch {
                    anchors: std::mem::take(&mut current),
                    pools: keys.iter().copied().collect(),
                });
                keys.clear();
                candidate = keys.clone();
                candidate.insert(a.origin);
                candidate.insert(base + a.node / ROW);
                if self.originals[a.origin].prefix.iter().any(|&v| v != 0) {
                    candidate.insert(base + self.one / ROW);
                }
            }
            keys = candidate;
            current.push(i);
        }
        if !current.is_empty() {
            anchor_batches.push(Batch {
                anchors: current,
                pools: keys.into_iter().collect(),
            });
        }
        let mut arithmetic_pools = Vec::new();
        for p in &self.plan.parts {
            let keys = p
                .ports
                .iter()
                .map(|&i| base + i / ROW)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            if keys.len() + 1 > pcs::MAX_ROOTS {
                return Err("packet needs further canonical page splitting".into());
            }
            arithmetic_pools.push(keys);
        }
        let mut consumers = vec![0; pools];
        for keys in anchor_batches
            .iter()
            .map(|b| &b.pools)
            .chain(arithmetic_pools.iter())
        {
            for &p in keys {
                consumers[p] += 1;
            }
        }
        let schedule = Schedule {
            anchor_batches,
            arithmetic_pools,
            consumers,
        };
        if let Some(limits) = &self.streaming {
            streaming::admit(self, &schedule, limits)?;
        } else {
            admit_schedule(&schedule)?;
        }
        Ok(schedule)
    }
    /// Approved Graphs use sorted dependency sets; hybrid/raw machines may
    /// use fixed role-ordered ports. Each variant has its own canonical digest.
    pub fn packet_plan_digest(&self) -> Result<String, String> {
        if self.machine.is_some() {
            self.machine_plan_digest()
        } else if self.hybrid.is_some() {
            self.hybrid_plan_digest()
        } else {
            self.plan.digest()
        }
    }
    pub fn public_json(&self) -> Result<Value, String> {
        let mut out = json!({"schema":"deepseek-approved-graph-trace-statement-v1","policy_sha256":sha(POLICY),"binding":self.binding,"approved_graph_sha256":self.original_graph_digest,"packet_plan_sha256":self.packet_plan_digest()?,"one_node":self.one,"originals":self.originals.iter().map(|o|json!({"root":root_json(&o.root),"prefix":o.prefix,"label":o.label})).collect::<Vec<_>>(),"anchors":self.anchors.iter().map(|a|json!({"id":a.id,"node":a.node,"origin":a.origin,"index":a.index})).collect::<Vec<_>>(),"public_controls":self.controls});
        if let Some(r) = &self.machine {
            out["schema"] = json!("deepseek-approved-machine-trace-statement-v1");
            out.as_object_mut().unwrap().remove("approved_graph_sha256");
            out["approved_machine"] = r.machine.identity()?;
        }
        if let Some(r) = &self.hybrid {
            out["schema"] = json!("deepseek-approved-hybrid-trace-statement-v1");
            out.as_object_mut().unwrap().remove("approved_graph_sha256");
            out["approved_hybrid_recipe"] = json!({"projection":r.projection.projection,"recipe_sha256":r.projection.digest()?});
        }
        if self.training_aggregate {
            out["aggregate_profile"] = json!(if self.machine.as_ref()
                .map(|r| r.machine.identity())
                .transpose()?
                .is_some_and(|i| i["assembly_policy"] == bundle::PRIVATE_TRAINING_ASSEMBLY) {
                    "private126-training-2tib-v1"
                } else {
                    "fixed119-training-2tib-v1"
                });
        }
        if let Some(l) = &self.streaming {
            out["streaming_limits"] =
                json!({"max_total_bytes":l.max_total_bytes,"max_events":l.max_events});
        }
        Ok(out)
    }
    pub fn context(&self, scratch: &[Root]) -> Result<Vec<u8>, String> {
        if scratch.len() != self.graph.nodes.len().div_ceil(ROW) {
            return Err("scratch page inventory".into());
        }
        let mut b = b"DEEPSEEK-APPROVED-GRAPH-TRACE-v1\0".to_vec();
        b.extend(canonical(&self.public_json()?)?);
        b.extend(canonical(&json!(
            scratch.iter().map(root_json).collect::<Vec<_>>()
        ))?);
        Ok(sha(&b).into_bytes())
    }
}
#[derive(Clone)]
pub enum Event {
    View {
        pool: usize,
        expansion: Expansion,
    },
    Anchor {
        batch: usize,
        proof: pcs::multiproof::Proof,
    },
    Arithmetic {
        part: usize,
        local: Root,
        proof: ArgumentPacket,
        join: pcs::multiproof::Proof,
    },
}
#[derive(Clone)]
pub struct Proof {
    pub scratch: Vec<Root>,
    pub events: Vec<Event>,
}
#[derive(Default)]
pub struct Census {
    roots: BTreeMap<[u8; 32], (usize, usize, bool)>,
    aux: BTreeSet<[u8; 32]>,
    reserved: BTreeSet<[u8; 32]>,
}
impl Census {
    pub fn reserve(&mut self, d: [u8; 32]) -> Result<(), String> {
        if self.roots.contains_key(&d) || self.aux.contains(&d) {
            return Err("reserved digest alias".into());
        }
        self.reserved.insert(d);
        Ok(())
    }
    pub fn allocate(&mut self, r: &Root, original: bool) -> Result<(), String> {
        pcs::geometry(r).map_err(|_| "census root geometry")?;
        let d = r.commitment.root;
        if self.reserved.contains(&d)
            || self.aux.contains(&d)
            || self.roots.insert(d, (r.variables, 0, original)).is_some()
        {
            return Err("fresh tensor physical alias".into());
        }
        Ok(())
    }
    pub fn native(&mut self, roots: &[Root], proof: &pcs::Proof) -> Result<(), String> {
        if roots.len() != proof.responses.len() {
            return Err("native response inventory".into());
        }
        for r in roots {
            let a = self
                .roots
                .get_mut(&r.commitment.root)
                .ok_or("unallocated native root")?;
            if a.0 != r.variables {
                return Err("physical root geometry".into());
            }
            a.1 += 1;
            if a.1 > pcs::MAX_NATIVE_OPENINGS {
                return Err("global physical opening cap".into());
            }
        }
        for r in &proof.responses {
            for d in [r.mask_root, r.code_blind_root] {
                if self.roots.contains_key(&d) || self.reserved.contains(&d) || !self.aux.insert(d)
                {
                    return Err("native auxiliary physical alias".into());
                }
            }
        }
        Ok(())
    }
    pub fn arithmetic(
        &mut self,
        program: &crate::adamw_ssa::Program,
        groups: &[(String, Vec<usize>)],
        target: &Root,
        proof: &ArgumentPacket,
    ) -> Result<(), String> {
        let audit = package::audit_argument_packet_openings_with_options(
            program,
            groups,
            &[target.clone()],
            proof,
            options(),
        )
        .map_err(|_| "arithmetic audit")?;
        for a in &audit.charges {
            if a.digest != target.commitment.root {
                let r = Root {
                    variables: a.variables,
                    commitment: crate::hash_pcs::LigeroCommitment::with_hiding(a.digest, true),
                };
                self.allocate(&r, false)?;
            }
        }
        let targets = [target.clone()];
        let calls = argument::profiled_inverse_opening_roots(
            program,
            groups,
            &targets,
            &proof.data,
            argument::LookupProfile::CommittedInverseV1,
        )
        .map_err(|_| "arithmetic native call walk")?;
        for (roots, p) in calls {
            self.native(&roots, p)?;
        }
        Ok(())
    }
    pub fn receipt(&self) -> Value {
        let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        json!({"opening_charges":self.roots.iter().filter(|(_,(_,n,_))|*n>0).map(|(d,(v,n,o))|json!({"root":hex(d),"variables":v,"openings":n,"category":if *o{"original"}else{"internal"}})).collect::<Vec<_>>(),"auxiliary_digests":self.aux.iter().map(hex).collect::<Vec<_>>(),"reserved_digests":self.reserved.iter().map(hex).collect::<Vec<_>>()})
    }
}
fn functional(
    roots: &[Root],
    constraints: &[(usize, usize, usize, usize, E)],
    ctx: &[u8],
) -> Result<(Vec<Functional>, Transcript), String> {
    let mut t = Transcript::new(b"DEEPSEEK-GRAPH-TRACE-ZERO-JOIN-v1");
    t.absorb_bytes(ctx);
    let n = constraints.len().max(2).next_power_of_two();
    let point = (0..n.trailing_zeros())
        .map(|_| challenge_goldilocks2(&mut t))
        .collect::<Vec<_>>();
    let w = eq_weights(&point);
    let mut coeff = vec![vec![E::zero(); ROW]; roots.len()];
    for (i, &(a, ai, b, bi, m)) in constraints.iter().enumerate() {
        if ai >= ROW || bi >= ROW || a >= roots.len() || b >= roots.len() {
            return Err("join first-row selector".into());
        }
        coeff[a][ai] += w[i];
        coeff[b][bi] -= w[i] * m;
    }
    let forms = roots
        .iter()
        .zip(coeff)
        .map(|(r, c)| pcs::coefficient_functional(r, &c).map_err(|_| "graph join functional"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((forms, t))
}
pub fn anchor_statement(
    s: &Statement,
    batch: usize,
    keys: &[usize],
    roots: &[Root],
    context: &[u8],
) -> Result<(Vec<Functional>, Vec<u8>, Transcript), String> {
    let schedule = s.schedule()?;
    anchor_statement_approved(s, &schedule, batch, keys, roots, context)
}
pub fn anchor_statement_approved(
    s: &Statement,
    schedule: &Schedule,
    batch: usize,
    keys: &[usize],
    roots: &[Root],
    context: &[u8],
) -> Result<(Vec<Functional>, Vec<u8>, Transcript), String> {
    let b = schedule.anchor_batches.get(batch).ok_or("anchor batch")?;
    if b.pools != keys || keys.len() != roots.len() {
        return Err("anchor pool inventory".into());
    }
    let base = s.originals.len();
    let index = |p: usize| {
        keys.iter()
            .position(|&q| q == p)
            .ok_or("anchor required pool")
    };
    let mut constraints = Vec::new();
    for &a in &b.anchors {
        let a = &s.anchors[a];
        constraints.push((
            index(a.origin)?,
            a.index,
            index(base + a.node / ROW)?,
            a.node % ROW,
            E::from(1u64),
        ));
    }
    // A separate ONE page is needed only for a nonzero public prefix.
    // Zero-prefix equations subtract a zero multiple of any existing root;
    // including an unused ONE root would create an identically zero functional.
    let needs_one = keys
        .iter()
        .any(|&k| k < base && s.originals[k].prefix.iter().any(|&v| v != 0));
    let one = if needs_one {
        index(base + s.one / ROW)?
    } else {
        0
    };
    for &key in keys {
        if key < base {
            for (j, &v) in s.originals[key].prefix.iter().enumerate() {
                constraints.push((index(key)?, j, one, s.one % ROW, E::from(v as u64)));
            }
        }
    }
    let mut ctx = context.to_vec();
    ctx.extend(canonical(&json!({"anchor_batch":batch,"keys":keys,"roots":roots.iter().map(root_json).collect::<Vec<_>>()}))?);
    let (forms, t) = functional(roots, &constraints, &ctx)?;
    Ok((forms, ctx, t))
}
pub fn arithmetic_statement(
    s: &Statement,
    part: usize,
    keys: &[usize],
    sources: &[Root],
    local: &Root,
    context: &[u8],
) -> Result<(Vec<Root>, Vec<Functional>, Vec<u8>, Transcript), String> {
    let schedule = s.schedule()?;
    arithmetic_statement_approved(s, &schedule, part, keys, sources, local, context)
}
pub fn arithmetic_statement_approved(
    s: &Statement,
    schedule: &Schedule,
    part: usize,
    keys: &[usize],
    sources: &[Root],
    local: &Root,
    context: &[u8],
) -> Result<(Vec<Root>, Vec<Functional>, Vec<u8>, Transcript), String> {
    if schedule.arithmetic_pools.get(part) != Some(&keys.to_vec()) || sources.len() != keys.len() {
        return Err("arithmetic pool inventory".into());
    }
    let p = s.plan.parts.get(part).ok_or("part")?;
    let mut roots = sources.to_vec();
    roots.push(local.clone());
    let last = roots.len() - 1;
    let mut constraints = Vec::new();
    for (i, &node) in p.ports.iter().enumerate() {
        let pool = s.originals.len() + node / ROW;
        let j = keys
            .iter()
            .position(|&k| k == pool)
            .ok_or("arithmetic source pool")?;
        constraints.push((j, node % ROW, last, i + 1, E::from(1u64)));
    }
    let mut ctx = context.to_vec();
    ctx.extend(canonical(&json!({"arithmetic_part":part,"keys":keys,"roots":roots.iter().map(root_json).collect::<Vec<_>>()}))?);
    let (forms, t) = functional(&roots, &constraints, &ctx)?;
    Ok((roots, forms, ctx, t))
}
pub fn arithmetic_context(
    context: &[u8],
    part: usize,
    root: &Root,
    program: &crate::adamw_ssa::Program,
) -> Result<Vec<u8>, String> {
    let mut ctx = context.to_vec();
    ctx.extend(canonical(&json!({"part":part,"local":root_json(root),"program":program.digest().iter().map(|b|format!("{b:02x}")).collect::<String>()}))?);
    Ok(ctx)
}
fn take_pool(
    pool: usize,
    pools: &mut [Option<views::Verifier>],
    events: &[Event],
    cursor: &mut usize,
    census: &mut Census,
) -> Result<Root, String> {
    let v = pools
        .get_mut(pool)
        .and_then(Option::as_mut)
        .ok_or("unused pool requested")?;
    let path = v.path(v.next)?;
    for &n in path.iter().take(path.len() - 1) {
        if v.plan[n].children.iter().all(|&i| v.roots[i].is_none()) {
            let e = events.get(*cursor).ok_or("missing view event")?;
            let Event::View { pool: p, expansion } = e else {
                return Err("required view event order".into());
            };
            if *p != pool || expansion.node != n {
                return Err("view event identity".into());
            }
            let parent = v.roots[n].clone().ok_or("view parent root")?;
            for r in &expansion.children {
                census.allocate(r, false)?;
            }
            v.expand(expansion)?;
            let mut roots = vec![parent];
            roots.extend(expansion.children.clone());
            census.native(&roots, &expansion.proof.data)?;
            *cursor += 1;
        }
    }
    let root = v.roots[*path.last().unwrap()].clone().ok_or("leaf root")?;
    v.next += 1;
    Ok(root)
}
pub fn verify(s: &Statement, proof: &Proof) -> Result<Value, String> {
    if s.streaming.is_some() {
        return Err("streaming statement requires event reader".into());
    }
    let schedule = s.schedule()?;
    let context = s.context(&proof.scratch)?;
    let mut census = Census::default();
    census.reserve(super::unhex(&sha(&canonical(&s.public_json()?)?))?)?;
    for o in &s.originals {
        census.allocate(&o.root, true)?;
    }
    for r in &proof.scratch {
        if r.variables != 15 {
            return Err("scratch geometry".into());
        }
        census.allocate(r, false)?;
    }
    let sources = s
        .originals
        .iter()
        .map(|o| o.root.clone())
        .chain(proof.scratch.iter().cloned())
        .collect::<Vec<_>>();
    let mut pools = sources
        .into_iter()
        .zip(&schedule.consumers)
        .enumerate()
        .map(|(i, (root, &n))| {
            if n == 0 {
                Ok(None)
            } else {
                views::Verifier::new(&context, i, root, n).map(Some)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut cursor = 0;
    for (batch, b) in schedule.anchor_batches.iter().enumerate() {
        let roots = b
            .pools
            .iter()
            .map(|&p| take_pool(p, &mut pools, &proof.events, &mut cursor, &mut census))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(Event::Anchor {
            batch: got,
            proof: p,
        }) = proof.events.get(cursor)
        else {
            return Err("missing anchor join".into());
        };
        if *got != batch {
            return Err("anchor event order".into());
        }
        let (forms, ctx, mut t) = anchor_statement(s, batch, &b.pools, &roots, &context)?;
        pcs::multiproof::verify(&roots, &forms, E::zero(), &ctx, p, &mut t)
            .map_err(|_| "original anchor equality")?;
        census.native(&roots, &p.data)?;
        cursor += 1;
    }
    for (part, keys) in schedule.arithmetic_pools.iter().enumerate() {
        let roots = keys
            .iter()
            .map(|&p| take_pool(p, &mut pools, &proof.events, &mut cursor, &mut census))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(Event::Arithmetic {
            part: got,
            local,
            proof: p,
            join,
        }) = proof.events.get(cursor)
        else {
            return Err("missing arithmetic event".into());
        };
        if *got != part || local.variables != 15 {
            return Err("arithmetic event order/geometry".into());
        }
        census.allocate(local, false)?;
        let c = s.plan.compile_part(&s.graph, part, &s.controls)?;
        let mut ports = vec![0];
        ports.extend(c.input_words.iter().chain(&c.output_words).map(|w| w.raw));
        let groups = vec![("approved-graph-packet-ports".into(), ports)];
        census.reserve(c.circuit.program.digest())?;
        let ctx = arithmetic_context(&context, part, local, &c.circuit.program)?;
        options()
            .verify_argument(&c.circuit.program, &groups, &[local.clone()], &ctx, p)
            .map_err(|_| "arithmetic packet verification")?;
        census.arithmetic(&c.circuit.program, &groups, local, p)?;
        let (jroots, forms, jctx, mut t) =
            arithmetic_statement(s, part, keys, &roots, local, &context)?;
        pcs::multiproof::verify(&jroots, &forms, E::zero(), &jctx, join, &mut t)
            .map_err(|_| "arithmetic scratch-port equality")?;
        census.native(&jroots, &join.data)?;
        cursor += 1;
    }
    if cursor != proof.events.len() {
        return Err("trailing/duplicate proof event".into());
    }
    for p in pools.iter().flatten() {
        p.finish()?;
    }
    let mut receipt = census.receipt();
    receipt["schema"] = json!("deepseek-approved-graph-trace-receipt-v1");
    receipt["scope"] = json!("bounded-approved-graph");
    receipt["verified"] = json!(true);
    receipt["anchors_verified"] = json!(s.anchors.len());
    receipt["arithmetic_packets_verified"] = json!(s.plan.parts.len());
    receipt["context_sha256"] = json!(sha(&context));
    receipt["whole_training_verified"] = json!(false);
    receipt["full_step_verified"] = json!(false);
    receipt["whole_chain_verified"] = json!(false);
    Ok(receipt)
}

#[cfg(test)]
mod tests;
