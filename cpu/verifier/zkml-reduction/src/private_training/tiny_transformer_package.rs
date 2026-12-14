//! Frozen endpoint header, deterministic joins and lifetime accounting for the
//! tiny transformer. This module verifies component packets in a fixed stream;
//! its final result is an inventory report, never complete-proof acceptance.
//! `tiny_transformer::require_complete_proof` deliberately remains closed.
//!
//! A Coordinator inventories one approved package. The carried submodule
//! connects exactly two packages and inventories their allocations jointly.
//! No arbitrary cross-package root reuse or aggregate privacy/security theorem
//! is asserted. Endpoint helper roots
//! are fixed before new packet contexts; adaptive argument masks are globally
//! inventoried as packets arrive, against all already reserved endpoints.
use super::{
    argument, argument_root_policy, step_layout, tiny_transformer as tiny,
    tiny_transformer_inputs as inputs, tiny_transformer_layout as layout,
    tiny_transformer_word_join as join,
};
use crate::{
    adamw_logup_gkr as gkr,
    adamw_native_private_pcs::{self as pcs, Root},
    adamw_ssa::{Program, Wire},
    adamw_ssa_gkr as kernel, adamw_wire_logup as wiring,
    hash_pcs::LigeroCommitment,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use zkml_verifier::wire::{self, Reader};

/// Explicit transport selection only; the approved numerical relation,
/// statements, plans, transcript contexts and mathematical checks are unchanged.
#[path = "tiny_transformer_package/codec.rs"]
pub mod codec;

/// Public-plan-derived limits checked before reading each proof frame.
#[path = "tiny_transformer_package/frame_limits.rs"]
pub mod frame_limits;

pub const DOMAIN: &[u8] = b"MARIN-TINY792-FROZEN-PACKAGE-v1\0";
pub const MAX_HELPERS: usize = layout::MAX_PAGES + layout::MAX_PARTS * (layout::MAX_PAGES + 1);
pub const MAX_ACCOUNTED_ROOTS: usize = 4_000_000;
const MAGIC: &[u8; 8] = b"T792PK01";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Layout,
    Plan,
    Header,
    Statement,
    Root,
    Budget,
    Order,
    Proof,
    Incomplete,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelperRole {
    GlobalPage(usize),
    PacketPort(usize),
    PageReplica { page: usize, replica: usize },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperSpec {
    pub role: HelperRole,
    pub words: usize,
}
impl HelperSpec {
    pub fn label(&self) -> String {
        match self.role {
            HelperRole::GlobalPage(p) => format!("page/{p}"),
            HelperRole::PacketPort(p) => format!("port/{p}"),
            HelperRole::PageReplica { page, replica } => format!("page/{page}/replica/{replica}"),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RootRef {
    Boundary(usize),
    Helper(usize),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JoinKind {
    Sources,
    Outputs,
    Replica { page: usize, parent: usize },
    Ports { first: usize, end: usize },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinSpec {
    pub kind: JoinKind,
    pub roots: Vec<RootRef>,
    pub plan: join::Plan,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Input(usize),
    WordJoin(usize),
    Arithmetic(usize),
}
#[derive(Clone, Debug)]
pub struct Plan {
    /// Verifier-selected internal LogUp mask protocol; transport is separate.
    pub mask_profile: gkr::MaskProfile,
    pub fp32_lowering: super::fp32_graph::Fp32Lowering,
    pub packet_planner: layout::PacketPlanner,
    pub lookup_profile: argument::LookupProfile,
    pub native_opening_mode: pcs::OpeningMode,
    pub step: tiny::ExecutionStep,
    pub graph_sha256: [u8; 32],
    pub layout_sha256: [u8; 32],
    pub helpers: Vec<HelperSpec>,
    pub joins: Vec<JoinSpec>,
    pub events: Vec<Event>,
    pub expected_openings: Vec<usize>,
    canonical_digest: [u8; 32],
}
fn role_index(role: tiny::Role) -> Result<usize, Error> {
    tiny::role_specs()
        .iter()
        .position(|s| s.role == role)
        .ok_or(Error::Plan)
}
fn boundary_label(i: usize) -> String {
    format!("boundary/{i}")
}
fn word(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&(value as u64).to_le_bytes());
}
impl Plan {
    pub fn options(&self, codec: codec::ProofCodec) -> codec::ProofOptions {
        codec::ProofOptions::new(codec, self.mask_profile)
            .with_fp32_lowering(self.fp32_lowering)
            .with_packet_planner(self.packet_planner)
            .with_lookup_profile(self.lookup_profile)
            .with_native_opening_mode(self.native_opening_mode)
    }
    pub fn from_layout_with_options(
        l: &layout::Layout,
        options: codec::ProofOptions,
    ) -> Result<Self, Error> {
        options.validate().map_err(|_| Error::Plan)?;
        if l.planner != options.packet_planner { return Err(Error::Layout); }
        let mut p = Self::from_layout_selected(l, options.mask_profile, options.fp32_lowering)?;
        p.fp32_lowering = options.fp32_lowering;
        p.lookup_profile = options.lookup_profile;
        p.native_opening_mode = options.native_opening_mode;
        p.canonical_digest = p.digest();
        p.validate()?;
        Ok(p)
    }
    fn slot(&self, r: RootRef) -> Result<join::RootSlot, Error> {
        match r {
            RootRef::Boundary(i) => {
                let s = tiny::role_specs().get(i).cloned().ok_or(Error::Plan)?;
                Ok(join::RootSlot {
                    role: boundary_label(i),
                    words: s.words,
                })
            }
            RootRef::Helper(i) => {
                let h = self.helpers.get(i).ok_or(Error::Plan)?;
                Ok(join::RootSlot {
                    role: h.label(),
                    words: h.words,
                })
            }
        }
    }
    fn add_join(
        &mut self,
        kind: JoinKind,
        roots: Vec<RootRef>,
        pairs: Vec<join::Pair>,
    ) -> Result<(), Error> {
        let slots = roots
            .iter()
            .map(|&r| self.slot(r))
            .collect::<Result<Vec<_>, _>>()?;
        let plan = join::Plan { slots, pairs };
        plan.validate().map_err(|_| Error::Plan)?;
        self.joins.push(JoinSpec { kind, roots, plan });
        Ok(())
    }
    fn endpoint_join(
        &mut self,
        kind: JoinKind,
        maps: &[layout::RoleMap],
        padding: Option<(layout::WordRef, usize, usize)>,
    ) -> Result<(), Error> {
        let mut pages = maps
            .iter()
            .flat_map(|m| m.words.iter().map(|w| w.page))
            .collect::<BTreeSet<_>>();
        if let Some((zero, page, _)) = padding {
            pages.insert(zero.page);
            pages.insert(page);
        }
        let mut roots = maps
            .iter()
            .map(|m| role_index(m.role).map(RootRef::Boundary))
            .collect::<Result<Vec<_>, _>>()?;
        roots.extend(pages.iter().map(|&p| RootRef::Helper(p)));
        let slots = roots
            .iter()
            .copied()
            .enumerate()
            .map(|(i, r)| (r, i))
            .collect::<BTreeMap<_, _>>();
        let mut pairs = Vec::new();
        for map in maps {
            let left = slots[&RootRef::Boundary(role_index(map.role)?)];
            for (i, w) in map.words.iter().enumerate() {
                pairs.push(join::Pair {
                    left_slot: left,
                    left_index: i,
                    right_slot: slots[&RootRef::Helper(w.page)],
                    right_index: w.offset,
                });
            }
        }
        if let Some((zero, page, logical)) = padding {
            for i in logical..layout::PAGE_WORDS {
                pairs.push(join::Pair {
                    left_slot: slots[&RootRef::Helper(page)],
                    left_index: i,
                    right_slot: slots[&RootRef::Helper(zero.page)],
                    right_index: zero.offset,
                });
            }
        }
        self.add_join(kind, roots, pairs)
    }
    fn route_page(
        &mut self,
        page: usize,
        parent: usize,
        base: usize,
        consumers: &[usize],
        assignments: &mut BTreeMap<(usize, usize), usize>,
        replicas: &mut usize,
    ) -> Result<(), Error> {
        if base >= pcs::MAX_NATIVE_OPENINGS {
            return Err(Error::Budget);
        }
        let capacity = pcs::MAX_NATIVE_OPENINGS - base;
        if consumers.len() <= capacity {
            for &batch in consumers {
                assignments.insert((batch, page), parent);
            }
            return Ok(());
        }
        // Reserve one parent opening for ONE joint copy to <=31 children.
        let direct = capacity - 1;
        for &batch in &consumers[..direct] {
            assignments.insert((batch, page), parent);
        }
        let remaining = &consumers[direct..];
        let children = remaining
            .len()
            .div_ceil(pcs::MAX_NATIVE_OPENINGS - 1)
            .min(join::MAX_ROOTS - 1);
        let width = remaining.len().div_ceil(children);
        let mut child_ids = Vec::new();
        for _ in 0..children {
            let id = self.helpers.len();
            self.helpers.push(HelperSpec {
                role: HelperRole::PageReplica {
                    page,
                    replica: *replicas,
                },
                words: self.helpers[parent].words,
            });
            *replicas += 1;
            child_ids.push(id);
        }
        let roots = std::iter::once(parent)
            .chain(child_ids.iter().copied())
            .map(RootRef::Helper)
            .collect();
        let mut pairs = Vec::new();
        for (child, _) in child_ids.iter().enumerate() {
            for i in 0..self.helpers[parent].words {
                pairs.push(join::Pair {
                    left_slot: 0,
                    left_index: i,
                    right_slot: child + 1,
                    right_index: i,
                });
            }
        }
        self.add_join(JoinKind::Replica { page, parent }, roots, pairs)?;
        for (&id, group) in child_ids.iter().zip(remaining.chunks(width)) {
            self.route_page(page, id, 1, group, assignments, replicas)?;
        }
        Ok(())
    }
    /// Only an independently reconstructed canonical Layout is authority.
    /// No parsed prover plan can construct this value or its private seal.
    pub fn from_layout(l: &layout::Layout) -> Result<Self, Error> {
        Self::from_layout_with_profile(l, gkr::MaskProfile::SeparateV1)
    }
    /// Select a canonical mask protocol before freezing header and event contexts.
    /// This selection is public authority, never inferred from supplied roots.
    pub fn from_layout_with_profile(
        l: &layout::Layout,
        mask_profile: gkr::MaskProfile,
    ) -> Result<Self, Error> {
        if l.planner != layout::PacketPlanner::ConservativeV1 { return Err(Error::Layout); }
        Self::from_layout_selected(l, mask_profile, super::fp32_graph::Fp32Lowering::IndependentV1)
    }
    fn from_layout_selected(
        l: &layout::Layout,
        mask_profile: gkr::MaskProfile,
        fp32_lowering: super::fp32_graph::Fp32Lowering,
    ) -> Result<Self, Error> {
        l.validate().map_err(|_| Error::Layout)?;
        let mut p = Self {
            mask_profile,
            fp32_lowering,
            packet_planner: l.planner,
            lookup_profile: argument::LookupProfile::FractionTree(mask_profile),
            native_opening_mode: pcs::OpeningMode::Paths,
            step: l.step,
            graph_sha256: l.graph_sha256,
            layout_sha256: l.digest(),
            helpers: Vec::new(),
            joins: Vec::new(),
            events: Vec::new(),
            expected_openings: Vec::new(),
            canonical_digest: [0; 32],
        };
        for page in 0..l.page_count {
            p.helpers.push(HelperSpec {
                role: HelperRole::GlobalPage(page),
                words: layout::PAGE_WORDS,
            });
        }
        for (part, desc) in l.parts.iter().enumerate() {
            p.helpers.push(HelperSpec {
                role: HelperRole::PacketPort(part),
                words: desc.port_nodes.len(),
            });
        }
        p.endpoint_join(JoinKind::Sources, &l.sources, None)?;
        let zero = l
            .parts
            .iter()
            .find_map(|part| {
                part.graph
                    .nodes
                    .iter()
                    .enumerate()
                    .skip(part.graph.input_len)
                    .find_map(|(local, node)| {
                        matches!(node, super::fp32_graph::Node::Const { bits: 0 }).then_some(
                            layout::WordRef::for_node(
                                part.first_node + local - part.graph.input_len,
                            ),
                        )
                    })
            })
            .ok_or(Error::Plan)?;
        let last = l.page_count.checked_sub(1).ok_or(Error::Layout)?;
        let logical = l.page_logical_words(last).map_err(|_| Error::Layout)?;
        let padding = (logical < layout::PAGE_WORDS).then_some((zero, last, logical));
        if l.step == tiny::ExecutionStep::Fresh {
            p.endpoint_join(JoinKind::Outputs, &l.outputs, padding)?;
        } else {
            // Carried scales/history make output nodes span additional pages.
            // Partition only by public role/page geometry; every role remains
            // whole and appears exactly once. Do not enlarge the PCS root cap.
            let mut first = 0;
            while first < l.outputs.len() {
                let mut pages = BTreeSet::new();
                let mut end = first;
                while end < l.outputs.len() {
                    let mut candidate = pages.clone();
                    candidate.extend(l.outputs[end].words.iter().map(|w| w.page));
                    if end + 1 - first + candidate.len() > join::MAX_ROOTS {
                        break;
                    }
                    pages = candidate;
                    end += 1;
                }
                if end == first {
                    return Err(Error::Plan);
                }
                p.endpoint_join(JoinKind::Outputs, &l.outputs[first..end], None)?;
                first = end;
            }
            if padding.is_some() {
                p.endpoint_join(JoinKind::Outputs, &[], padding)?;
            }
        }
        let mut base = vec![0; l.page_count];
        for j in &p.joins {
            for r in &j.roots {
                if let RootRef::Helper(page) = r {
                    base[*page] += 1;
                }
            }
        }
        // Greedily batch consecutive whole ports. A port is never split across
        // joins; each target has exactly one joining opening plus arithmetic.
        let mut batches = Vec::new();
        let mut start = 0;
        while start < l.parts.len() {
            let mut end = start;
            let mut pages = BTreeSet::new();
            let mut pairs = 0;
            while end < l.parts.len() {
                let mut candidate = pages.clone();
                candidate.extend(l.parts[end].pages());
                let next = pairs + l.parts[end].port_nodes.len();
                if end + 1 - start + candidate.len() > join::MAX_ROOTS || next > join::MAX_PAIRS {
                    break;
                }
                pages = candidate;
                pairs = next;
                end += 1;
            }
            if end == start {
                return Err(Error::Plan);
            }
            batches.push((start, end, pages));
            start = end;
        }
        let mut assignment = BTreeMap::new();
        for page in 0..l.page_count {
            let consumers = batches
                .iter()
                .enumerate()
                .filter_map(|(i, (_, _, pages))| pages.contains(&page).then_some(i))
                .collect::<Vec<_>>();
            let mut replicas = 0;
            p.route_page(
                page,
                page,
                base[page],
                &consumers,
                &mut assignment,
                &mut replicas,
            )?;
        }
        for (batch, (first, end, pages)) in batches.iter().enumerate() {
            let mut roots = (*first..*end)
                .map(|i| RootRef::Helper(l.page_count + i))
                .collect::<Vec<_>>();
            roots.extend(
                pages
                    .iter()
                    .map(|&page| RootRef::Helper(assignment[&(batch, page)])),
            );
            let slots = roots
                .iter()
                .copied()
                .enumerate()
                .map(|(i, r)| (r, i))
                .collect::<BTreeMap<_, _>>();
            let mut pairs = Vec::new();
            for part in *first..*end {
                for (i, w) in l.parts[part].port_map().into_iter().enumerate() {
                    pairs.push(join::Pair {
                        left_slot: slots[&RootRef::Helper(l.page_count + part)],
                        left_index: i,
                        right_slot: slots[&RootRef::Helper(assignment[&(batch, w.page)])],
                        right_index: w.offset,
                    });
                }
            }
            p.add_join(
                JoinKind::Ports {
                    first: *first,
                    end: *end,
                },
                roots,
                pairs,
            )?;
        }
        p.events
            .extend((0..inputs::components_for(l.step).len()).map(Event::Input));
        p.events.extend((0..p.joins.len()).map(Event::WordJoin));
        p.events.extend((0..l.parts.len()).map(Event::Arithmetic));
        p.expected_openings = vec![0; tiny::role_specs().len() + p.helpers.len()];
        for &component in inputs::components_for(l.step) {
            for role in inputs::expected_roles(component).map_err(|_| Error::Plan)? {
                p.expected_openings[role_index(role)?] += 1;
            }
        }
        for j in &p.joins {
            for &r in &j.roots {
                let i = p.index(r)?;
                p.expected_openings[i] += 1;
            }
        }
        for i in 0..l.parts.len() {
            p.expected_openings[tiny::role_specs().len() + l.page_count + i] += 1;
        }
        if p.helpers.len() > MAX_HELPERS
            || p.helpers
                .iter()
                .any(|s| s.words == 0 || s.words > layout::PAGE_WORDS)
            || p.expected_openings
                .iter()
                .any(|&n| n == 0 || n > pcs::MAX_NATIVE_OPENINGS)
        {
            return Err(Error::Budget);
        }
        p.canonical_digest = p.digest();
        Ok(p)
    }
    pub fn index(&self, r: RootRef) -> Result<usize, Error> {
        match r {
            RootRef::Boundary(i) if i < tiny::role_specs().len() => Ok(i),
            RootRef::Helper(i) if i < self.helpers.len() => Ok(tiny::role_specs().len() + i),
            _ => Err(Error::Root),
        }
    }
    pub fn digest(&self) -> [u8; 32] {
        let mut bytes = DOMAIN.to_vec();
        let options = self.options(codec::ProofCodec::Legacy);
        if options.is_registered_variant() {
            bytes.extend(b"registered-proof-options-v1\0");
            bytes.extend(options.bind_context(&[]));
        }
        // Preserve all historical SeparateV1 plan bytes. Packed is a different
        // approved proof protocol, even though its numerical layout is identical.
        if self.mask_profile == gkr::MaskProfile::PackedV1 {
            bytes.extend(b"logup-packed-mask-v1\0");
        }
        if self.step == tiny::ExecutionStep::CarriedSecond {
            bytes.extend(b"carried-second\0");
        }
        bytes.extend(self.graph_sha256);
        bytes.extend(self.layout_sha256);
        word(&mut bytes, self.helpers.len());
        for h in &self.helpers {
            let s = h.label();
            word(&mut bytes, s.len());
            bytes.extend(s.as_bytes());
            word(&mut bytes, h.words);
        }
        word(&mut bytes, self.joins.len());
        for j in &self.joins {
            let label = format!("{:?}", j.kind);
            word(&mut bytes, label.len());
            bytes.extend(label.as_bytes());
            word(&mut bytes, j.roots.len());
            for r in &j.roots {
                match *r {
                    RootRef::Boundary(i) => {
                        bytes.push(0);
                        word(&mut bytes, i)
                    }
                    RootRef::Helper(i) => {
                        bytes.push(1);
                        word(&mut bytes, i)
                    }
                }
            }
            bytes.extend(join::plan_digest(&j.plan).unwrap_or([0; 32]));
        }
        word(&mut bytes, self.events.len());
        for e in &self.events {
            let (tag, n) = match *e {
                Event::Input(n) => (0, n),
                Event::WordJoin(n) => (1, n),
                Event::Arithmetic(n) => (2, n),
            };
            bytes.push(tag);
            word(&mut bytes, n);
        }
        word(&mut bytes, self.expected_openings.len());
        for &n in &self.expected_openings {
            word(&mut bytes, n);
        }
        Sha256::digest(bytes).into()
    }
    pub fn validate(&self) -> Result<(), Error> {
        self.options(codec::ProofCodec::Legacy)
            .validate()
            .map_err(|_| Error::Plan)?;
        if self.digest() != self.canonical_digest {
            Err(Error::Plan)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone)]
pub struct Header {
    pub statement: tiny::Statement,
    pub graph_sha256: [u8; 32],
    pub layout_sha256: [u8; 32],
    pub plan_sha256: [u8; 32],
    pub helpers: Vec<Root>,
}
fn root_eq(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
fn boundary_root(b: &tiny::Boundary) -> Root {
    Root {
        variables: b.root.variables,
        commitment: LigeroCommitment::with_hiding(b.root.root, b.root.hide),
    }
}
impl Header {
    pub fn new(expected: &tiny::Statement, plan: &Plan, helpers: Vec<Root>) -> Result<Self, Error> {
        let h = Self {
            statement: expected.clone(),
            graph_sha256: plan.graph_sha256,
            layout_sha256: plan.layout_sha256,
            plan_sha256: plan.digest(),
            helpers,
        };
        h.validate(expected, plan)?;
        Ok(h)
    }
    pub fn validate(&self, expected: &tiny::Statement, plan: &Plan) -> Result<(), Error> {
        plan.validate()?;
        tiny::check_expected(&self.statement, expected).map_err(|_| Error::Statement)?;
        if tiny::execution_step(expected).map_err(|_| Error::Statement)? != plan.step
            || self.graph_sha256 != plan.graph_sha256
            || self.layout_sha256 != plan.layout_sha256
            || self.plan_sha256 != plan.digest()
            || self.helpers.len() != plan.helpers.len()
        {
            return Err(Error::Header);
        }
        let mut seen = HashSet::new();
        for r in self
            .statement
            .boundaries
            .iter()
            .map(boundary_root)
            .chain(self.helpers.iter().cloned())
        {
            if r.variables != pcs::MIN_VARIABLES
                || !r.commitment.hide
                || r.commitment.root == [0; 32]
                || !seen.insert(r.commitment.root)
            {
                return Err(Error::Root);
            }
            pcs::geometry(&r).map_err(|_| Error::Root)?;
        }
        Ok(())
    }
    pub fn root(&self, r: RootRef) -> Result<Root, Error> {
        match r {
            RootRef::Boundary(i) => self
                .statement
                .boundaries
                .get(i)
                .map(boundary_root)
                .ok_or(Error::Root),
            RootRef::Helper(i) => self.helpers.get(i).cloned().ok_or(Error::Root),
        }
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        wire::put_bytes(&mut out, &self.statement.to_bytes());
        out.extend(self.graph_sha256);
        out.extend(self.layout_sha256);
        out.extend(self.plan_sha256);
        word(&mut out, self.helpers.len());
        for r in &self.helpers {
            word(&mut out, r.variables);
            out.push(u8::from(r.commitment.hide));
            out.extend(r.commitment.root);
        }
        out
    }
    pub fn from_bytes(data: &[u8], expected: &tiny::Statement, plan: &Plan) -> Result<Self, Error> {
        plan.validate()?;
        let statement_bytes = expected.to_bytes().len();
        let exact = 8 + 8 + statement_bytes + 96 + 8 + 41 * plan.helpers.len();
        if data.len() != exact {
            return Err(Error::Header);
        }
        let mut r = Reader::new(data);
        if r.take(8).map_err(|_| Error::Header)? != MAGIC
            || r.read_len().map_err(|_| Error::Header)? != statement_bytes
        {
            return Err(Error::Header);
        }
        let statement =
            tiny::Statement::from_bytes(r.take(statement_bytes).map_err(|_| Error::Header)?)
                .map_err(|_| Error::Statement)?;
        let graph_sha256 = r.arr32().map_err(|_| Error::Header)?;
        let layout_sha256 = r.arr32().map_err(|_| Error::Header)?;
        let plan_sha256 = r.arr32().map_err(|_| Error::Header)?;
        if r.read_len().map_err(|_| Error::Header)? != plan.helpers.len() {
            return Err(Error::Header);
        }
        let mut helpers = Vec::with_capacity(plan.helpers.len());
        for _ in 0..plan.helpers.len() {
            let variables = r.usize().map_err(|_| Error::Header)?;
            let hide = r.bool().map_err(|_| Error::Header)?;
            let digest = r.arr32().map_err(|_| Error::Header)?;
            helpers.push(Root {
                variables,
                commitment: LigeroCommitment::with_hiding(digest, hide),
            });
        }
        r.finish().map_err(|_| Error::Header)?;
        let h = Self {
            statement,
            graph_sha256,
            layout_sha256,
            plan_sha256,
            helpers,
        };
        h.validate(expected, plan)?;
        Ok(h)
    }
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.to_bytes()).into()
    }
}
/// Existing input contexts bind all35 independently expected boundaries.
/// Every new arithmetic/join context additionally binds this complete header.
pub fn event_context(header: &Header, plan: &Plan, event: Event) -> Result<Vec<u8>, Error> {
    plan.validate()?;
    if !plan.events.contains(&event) {
        return Err(Error::Order);
    }
    if let Event::Input(i) = event {
        let base = inputs::context_with_profile(
            &header.statement,
            *inputs::components_for(plan.step)
                .get(i)
                .ok_or(Error::Order)?,
            plan.mask_profile,
        )
        .map_err(|_| Error::Statement)?;
        return Ok(plan.options(codec::ProofCodec::Legacy).bind_context(&base));
    }
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(header.digest());
    h.update(plan.digest());
    let (tag, n) = match event {
        Event::WordJoin(n) => (1u8, n),
        Event::Arithmetic(n) => (2, n),
        Event::Input(_) => unreachable!(),
    };
    h.update([tag]);
    h.update((n as u64).to_le_bytes());
    Ok(h.finalize().to_vec())
}

#[derive(Debug)]
#[cfg_attr(any(test, feature = "tiny-transformer-negative-tests"), derive(Clone))]
struct Account {
    variables: usize,
    hide: bool,
    openings: usize,
    endpoint: Option<usize>,
    /// Packed A/G masks have exactly two physical opening occurrences.
    exact_openings: Option<usize>,
}
/// Counts actual native PCS opening occurrences and globally distinct tensor,
/// sumcheck-mask and per-opening masking-tree allocations. It is not a proof.
#[cfg_attr(any(test, feature = "tiny-transformer-negative-tests"), derive(Clone))]
struct Census {
    mask_profile: gkr::MaskProfile,
    accounts: HashMap<[u8; 32], Account>,
    digests: HashSet<[u8; 32]>,
    masks: usize,
    /// New allocations, for the enclosing chain-wide collision inventory.
    pending_digests: Vec<[u8; 32]>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InventoryReport {
    pub endpoint_roots: usize,
    pub tensor_roots: usize,
    pub native_openings: usize,
    pub masking_trees: usize,
    pub verified_events: usize,
}
impl Census {
    fn new(header: &Header, plan: &Plan) -> Result<Self, Error> {
        let mut c = Self {
            mask_profile: plan.mask_profile,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        };
        for (i, root) in header
            .statement
            .boundaries
            .iter()
            .map(boundary_root)
            .chain(header.helpers.iter().cloned())
            .enumerate()
        {
            c.allocate(&root, Some(i))?;
        }
        if c.accounts.len() != plan.expected_openings.len() {
            return Err(Error::Header);
        }
        Ok(c)
    }
    fn fresh_digest(&mut self, d: [u8; 32]) -> Result<(), Error> {
        if self.digests.len() >= MAX_ACCOUNTED_ROOTS || d == [0; 32] || !self.digests.insert(d) {
            return Err(Error::Root);
        }
        self.pending_digests.push(d);
        Ok(())
    }
    fn allocate(&mut self, r: &Root, endpoint: Option<usize>) -> Result<(), Error> {
        pcs::geometry(r).map_err(|_| Error::Root)?;
        self.fresh_digest(r.commitment.root)?;
        self.accounts.insert(
            r.commitment.root,
            Account {
                variables: r.variables,
                hide: r.commitment.hide,
                openings: 0,
                endpoint,
                exact_openings: None,
            },
        );
        Ok(())
    }
    fn opening(&mut self, roots: &[Root], p: &pcs::Proof) -> Result<(), Error> {
        if roots.is_empty() || roots.len() > pcs::MAX_ROOTS || roots.len() != p.responses.len() {
            return Err(Error::Proof);
        }
        for (r, response) in roots.iter().zip(&p.responses) {
            self.opening_response(r, response)?;
        }
        Ok(())
    }
    fn opening_response(&mut self, r: &Root, response: &pcs::Response) -> Result<(), Error> {
        let a = self
            .accounts
            .get_mut(&r.commitment.root)
            .ok_or(Error::Root)?;
        if a.variables != r.variables || a.hide != r.commitment.hide {
            return Err(Error::Root);
        }
        a.openings += 1;
        if a.openings > pcs::MAX_NATIVE_OPENINGS {
            return Err(Error::Budget);
        }
        // These trees are not data tensors and receive no new PCS budget.
        // Reusing any physical digest as a fresh masking allocation fails.
        self.fresh_digest(response.mask_root)?;
        self.fresh_digest(response.code_blind_root)?;
        self.masks += 2;
        Ok(())
    }
    fn allocate_layers(&mut self, layers: &[gkr::LayerRoots]) -> Result<(), Error> {
        if layers.is_empty() || layers.len() > gkr::MAX_QUERY_VARIABLES + 1 {
            return Err(Error::Proof);
        }
        for l in layers {
            self.allocate(&l.p, None)?;
            self.allocate(&l.q, None)?;
        }
        Ok(())
    }
    fn allocate_relation(&mut self, p: &gkr::RelationProof) -> Result<(), Error> {
        self.allocate(&p.algebra, None)?;
        match self.mask_profile {
            gkr::MaskProfile::SeparateV1 => self.allocate(&p.additive, None),
            gkr::MaskProfile::PackedV1 => {
                if !root_eq(&p.algebra, &p.additive) {
                    return Err(Error::Root);
                }
                self.accounts
                    .get_mut(&p.algebra.commitment.root)
                    .ok_or(Error::Root)?
                    .exact_openings = Some(2);
                Ok(())
            }
        }
    }
    fn allocate_wiring(&mut self, p: &wiring::Proof) -> Result<(), Error> {
        self.allocate_layers(&p.witness_layers)?;
        self.allocate_layers(&p.table_layers)?;
        self.allocate(&p.inverses, None)?;
        self.allocate_relation(&p.root_relation)?;
        for r in p.witness_relations.iter().chain(&p.table_relations) {
            self.allocate_relation(r)?;
        }
        Ok(())
    }
    fn allocate_kernel(&mut self, p: &kernel::Proof) -> Result<(), Error> {
        for r in [
            &p.linear.algebra,
            &p.linear.additive,
            &p.mul.algebra,
            &p.mul.additive,
        ] {
            self.allocate(r, None)?;
        }
        Ok(())
    }
    fn allocate_argument(&mut self, p: &argument::Proof) -> Result<(), Error> {
        for r in [
            &p.arithmetic_statement.witness,
            &p.arithmetic_statement.operands,
            &p.ports,
        ] {
            self.allocate(r, None)?;
        }
        if let Some(r) = &p.byte_queries {
            self.allocate(r, None)?;
        }
        self.allocate_kernel(&p.arithmetic)?;
        self.allocate_wiring(&p.wire_reads)?;
        self.allocate_wiring(&p.port_reads)?;
        for extra in &p.extra {
            self.allocate(&extra.statement.operands, None)?;
            self.allocate_kernel(&extra.arithmetic)?;
            self.allocate_wiring(&extra.wire_reads)?;
        }
        if let Some(b) = &p.bytes {
            self.allocate(&b.multiplicities, None)?;
            self.allocate_layers(&b.witness_layers)?;
            self.allocate_layers(&b.table_layers)?;
            self.allocate(&b.inverses, None)?;
            self.allocate_relation(&b.root_relation)?;
            for r in b.witness_relations.iter().chain(&b.table_relations) {
                self.allocate_relation(r)?;
            }
        }
        Ok(())
    }
    fn kernel_openings(
        &mut self,
        st: &kernel::Statement,
        p: &kernel::Proof,
        primary: bool,
    ) -> Result<(), Error> {
        if primary {
            self.opening(&[st.witness.clone()], &p.constant)?;
        } else if !p.constant.responses.is_empty() {
            return Err(Error::Proof);
        }
        for k in [&p.linear, &p.mul] {
            self.opening(&[k.additive.clone()], &k.mask_sum_open)?;
            self.opening(
                &[st.operands.clone(), k.algebra.clone(), k.additive.clone()],
                &k.terminal_open,
            )?;
        }
        Ok(())
    }
    fn relation_openings(
        &mut self,
        sources: Vec<Root>,
        p: &gkr::RelationProof,
    ) -> Result<(), Error> {
        self.opening(&[p.additive.clone()], &p.mask_sum_open)?;
        let mut roots = Vec::new();
        for r in sources
            .into_iter()
            .chain([p.algebra.clone(), p.additive.clone()])
        {
            if !roots.iter().any(|x| root_eq(x, &r)) {
                roots.push(r);
            }
        }
        self.opening(&roots, &p.terminal_open)
    }
    fn tree_openings(
        &mut self,
        w: &[gkr::LayerRoots],
        t: &[gkr::LayerRoots],
        inverse: &Root,
        root: &gkr::RelationProof,
        wr: &[gkr::RelationProof],
        tr: &[gkr::RelationProof],
    ) -> Result<(), Error> {
        if w.len() != wr.len() + 1 || t.len() != tr.len() + 1 || w.is_empty() || t.is_empty() {
            return Err(Error::Proof);
        }
        self.relation_openings(
            vec![
                w[0].p.clone(),
                w[0].q.clone(),
                t[0].p.clone(),
                t[0].q.clone(),
                inverse.clone(),
            ],
            root,
        )?;
        for (layers, proofs) in [(w, wr), (t, tr)] {
            for (i, p) in proofs.iter().enumerate() {
                self.relation_openings(
                    vec![
                        layers[i].p.clone(),
                        layers[i].q.clone(),
                        layers[i + 1].p.clone(),
                        layers[i + 1].q.clone(),
                    ],
                    p,
                )?;
            }
        }
        Ok(())
    }
    fn wiring_openings(
        &mut self,
        p: &wiring::Proof,
        witness: &Root,
        operands: &Root,
    ) -> Result<(), Error> {
        self.tree_openings(
            &p.witness_layers,
            &p.table_layers,
            &p.inverses,
            &p.root_relation,
            &p.witness_relations,
            &p.table_relations,
        )?;
        let w = p.witness_layers.last().ok_or(Error::Proof)?;
        let t = p.table_layers.last().ok_or(Error::Proof)?;
        self.opening(
            &[
                w.p.clone(),
                w.q.clone(),
                operands.clone(),
                t.p.clone(),
                t.q.clone(),
                witness.clone(),
            ],
            &p.leaf_open,
        )
    }
    fn argument(
        &mut self,
        program: &Program,
        groups: &[(String, Vec<Wire>)],
        targets: &[Root],
        p: &argument::Proof,
    ) -> Result<(), Error> {
        argument_root_policy::validate_with_profile(p, targets, self.mask_profile)
            .map_err(|_| Error::Root)?;
        self.allocate_argument(p)?;
        self.kernel_openings(&p.arithmetic_statement, &p.arithmetic, true)?;
        self.wiring_openings(
            &p.wire_reads,
            &p.arithmetic_statement.witness,
            &p.arithmetic_statement.operands,
        )?;
        for extra in &p.extra {
            self.kernel_openings(&extra.statement, &extra.arithmetic, false)?;
            self.wiring_openings(
                &extra.wire_reads,
                &extra.statement.witness,
                &extra.statement.operands,
            )?;
        }
        self.wiring_openings(&p.port_reads, &p.arithmetic_statement.witness, &p.ports)?;
        let groups = argument::approved_groups(program, groups).map_err(|_| Error::Plan)?;
        let l = step_layout::plan(program.wires, &groups).map_err(|_| Error::Plan)?;
        let mut endpoints = targets.to_vec();
        if let Some(r) = &p.byte_queries {
            endpoints.push(r.clone());
        }
        if p.joins.len() != l.slots.len().div_ceil(step_layout::BATCH_SIZE) {
            return Err(Error::Proof);
        }
        for (i, slots) in l.slots.chunks(step_layout::BATCH_SIZE).enumerate() {
            let arities = slots
                .iter()
                .map(|s| {
                    (s.local_len.max(step_layout::BLOCK_LEN))
                        .next_power_of_two()
                        .trailing_zeros()
                })
                .collect::<BTreeSet<_>>();
            let mut roots = vec![p.ports.clone(); arities.len()];
            let start = i * step_layout::BATCH_SIZE;
            roots.extend_from_slice(
                endpoints
                    .get(start..start + slots.len())
                    .ok_or(Error::Proof)?,
            );
            self.opening(&roots, &p.joins[i])?;
        }
        if let (Some(r), Some(b)) = (&p.byte_queries, &p.bytes) {
            self.tree_openings(
                &b.witness_layers,
                &b.table_layers,
                &b.inverses,
                &b.root_relation,
                &b.witness_relations,
                &b.table_relations,
            )?;
            let w = b.witness_layers.last().ok_or(Error::Proof)?;
            let t = b.table_layers.last().ok_or(Error::Proof)?;
            self.opening(
                &[
                    w.p.clone(),
                    w.q.clone(),
                    r.clone(),
                    t.p.clone(),
                    b.multiplicities.clone(),
                    t.q.clone(),
                ],
                &b.leaf_open,
            )?;
        }
        Ok(())
    }
    fn finish(self, plan: &Plan, events: usize) -> Result<InventoryReport, Error> {
        self.finish_with_extra(plan, events, &vec![0; plan.expected_openings.len()])
    }
    fn finish_with_extra(
        self,
        plan: &Plan,
        events: usize,
        extra: &[usize],
    ) -> Result<InventoryReport, Error> {
        if extra.len() != plan.expected_openings.len() {
            return Err(Error::Plan);
        }
        for a in self.accounts.values() {
            if a.openings == 0 || a.openings > pcs::MAX_NATIVE_OPENINGS {
                return Err(Error::Budget);
            }
            if a.exact_openings
                .is_some_and(|expected| a.openings != expected)
            {
                return Err(Error::Incomplete);
            }
            if let Some(i) = a.endpoint {
                if a.openings != plan.expected_openings[i] + extra[i] {
                    return Err(Error::Incomplete);
                }
            }
        }
        Ok(InventoryReport {
            endpoint_roots: plan.expected_openings.len(),
            tensor_roots: self.accounts.len(),
            native_openings: self.accounts.values().map(|a| a.openings).sum(),
            masking_trees: self.masks,
            verified_events: events,
        })
    }
}
/// Physical tensor charges from an audit. These are public commitment metadata,
/// not private tensor values and not evidence that an opening is correct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargeCategory {
    Endpoint,
    InternalTensor,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootCharge {
    pub digest: [u8; 32],
    pub variables: usize,
    pub category: ChargeCategory,
    pub native_openings: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpeningAudit {
    pub charges: Vec<RootCharge>,
    pub native_openings: usize,
    pub masking_trees: usize,
    pub maximum_native_openings: usize,
}
/// Metadata-only audit of ONE argument packet using the SAME allocation and
/// opening walker as the ordered package coordinator. It does not verify any
/// algebra, sumcheck, PCS opening, endpoint authority or complete package. The
/// caller must independently approve program/groups/targets and verify the
/// argument. Future package endpoints are not known in this isolated scope.
/// This provides no order bypass and cannot advance a Coordinator.
pub fn audit_argument_openings(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    proof: &argument::Proof,
) -> Result<OpeningAudit, Error> {
    audit_argument_openings_with_profile(
        program,
        groups,
        targets,
        proof,
        gkr::MaskProfile::SeparateV1,
    )
}

/// Explicit protocol version of the same metadata-only physical opening audit.
pub fn audit_argument_openings_with_profile(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    proof: &argument::Proof,
    mask_profile: gkr::MaskProfile,
) -> Result<OpeningAudit, Error> {
    // Match argument::program_chunks' public size rule without cloning the
    // large approved gate vectors merely to count their chunks.
    let body_rows = (1usize << kernel::MAX_TRACE_VARIABLES) - 1;
    let chunks = program
        .linear
        .len()
        .saturating_sub(1)
        .max(program.mul.len())
        .max(1)
        .div_ceil(body_rows);
    if !program.shape_ok()
        || chunks > argument::MAX_CHUNKS
        || targets.len() != groups.len()
        || chunks != proof.extra.len() + 1
    {
        return Err(Error::Plan);
    }
    let mut census = Census {
        mask_profile,
        accounts: HashMap::new(),
        digests: HashSet::new(),
        masks: 0,
        pending_digests: Vec::new(),
    };
    for (index, root) in targets.iter().enumerate() {
        census.allocate(root, Some(index))?;
    }
    census.argument(program, groups, targets, proof)?;
    if census.accounts.values().any(|account| {
        account
            .exact_openings
            .is_some_and(|expected| account.openings != expected)
    }) {
        return Err(Error::Incomplete);
    }
    let mut charges = census
        .accounts
        .iter()
        .map(|(&digest, account)| RootCharge {
            digest,
            variables: account.variables,
            category: if account.endpoint.is_some() {
                ChargeCategory::Endpoint
            } else {
                ChargeCategory::InternalTensor
            },
            native_openings: account.openings,
        })
        .collect::<Vec<_>>();
    charges.sort_by_key(|charge| charge.digest);
    if charges.iter().any(|charge| charge.native_openings == 0) {
        return Err(Error::Proof);
    }
    Ok(OpeningAudit {
        native_openings: charges.iter().map(|charge| charge.native_openings).sum(),
        maximum_native_openings: charges
            .iter()
            .map(|charge| charge.native_openings)
            .max()
            .ok_or(Error::Proof)?,
        masking_trees: census.masks,
        charges,
    })
}

/// One ordered, poisoned-on-error verifier session. It retains only metadata
/// after each proof. Callers can decode/verify/drop one bounded packet at a time.
/// Finishing yields an inventory report and does not open the full-proof gate.
pub struct Coordinator<'a> {
    header: &'a Header,
    plan: &'a Plan,
    census: Census,
    next: usize,
    poisoned: bool,
}
impl<'a> Coordinator<'a> {
    pub fn new(
        expected: &tiny::Statement,
        header: &'a Header,
        plan: &'a Plan,
    ) -> Result<Self, Error> {
        header.validate(expected, plan)?;
        Ok(Self {
            header,
            plan,
            census: Census::new(header, plan)?,
            next: 0,
            poisoned: false,
        })
    }
    fn begin(&mut self, event: Event) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Order);
        }
        self.poisoned = true;
        if self.plan.events.get(self.next) != Some(&event) {
            return Err(Error::Order);
        }
        Ok(())
    }
    fn advance(&mut self) {
        self.next += 1;
        self.poisoned = false;
    }
    pub fn verify_input(&mut self, index: usize, p: &argument::Proof) -> Result<(), Error> {
        if self
            .plan
            .options(codec::ProofCodec::Legacy)
            .is_registered_variant()
        {
            self.poisoned = true;
            return Err(Error::Plan);
        }
        self.begin(Event::Input(index))?;
        let component = *inputs::components_for(self.plan.step)
            .get(index)
            .ok_or(Error::Order)?;
        let (program, groups) = inputs::approved(component).map_err(|_| Error::Plan)?;
        let targets =
            inputs::targets(&self.header.statement, component).map_err(|_| Error::Statement)?;
        let context = event_context(self.header, self.plan, Event::Input(index))?;
        self.census.argument(&program, &groups, &targets, p)?;
        argument::verify_with_profile(
            &program,
            &groups,
            &targets,
            &context,
            p,
            self.plan.mask_profile,
        )
        .map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }
    pub fn join_statement(&self, index: usize) -> Result<join::Statement, Error> {
        let spec = self.plan.joins.get(index).ok_or(Error::Order)?;
        join::Statement::new(
            &spec.plan,
            spec.roots
                .iter()
                .map(|&r| self.header.root(r))
                .collect::<Result<Vec<_>, _>>()?,
            event_context(self.header, self.plan, Event::WordJoin(index))?,
        )
        .map_err(|_| Error::Plan)
    }
    pub fn verify_join(&mut self, index: usize, p: &join::Proof) -> Result<(), Error> {
        if self
            .plan
            .options(codec::ProofCodec::Legacy)
            .is_registered_variant()
        {
            self.poisoned = true;
            return Err(Error::Plan);
        }
        self.begin(Event::WordJoin(index))?;
        let st = self.join_statement(index)?;
        let spec = &self.plan.joins[index];
        self.census.opening(&st.roots, &p.opening)?;
        join::verify(&spec.plan, &st, p).map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }
    pub fn verify_arithmetic(
        &mut self,
        l: &layout::Layout,
        index: usize,
        p: &argument::Proof,
    ) -> Result<(), Error> {
        if self
            .plan
            .options(codec::ProofCodec::Legacy)
            .is_registered_variant()
        {
            self.poisoned = true;
            return Err(Error::Plan);
        }
        self.begin(Event::Arithmetic(index))?;
        l.validate().map_err(|_| Error::Layout)?;
        if l.digest() != self.plan.layout_sha256 || l.graph_sha256 != self.plan.graph_sha256 {
            return Err(Error::Layout);
        }
        let (program, groups) = layout::approved_part(l, index).map_err(|_| Error::Plan)?;
        let targets = vec![self.header.root(RootRef::Helper(l.page_count + index))?];
        let context = event_context(self.header, self.plan, Event::Arithmetic(index))?;
        self.census.argument(&program, &groups, &targets, p)?;
        argument::verify_with_profile(
            &program,
            &groups,
            &targets,
            &context,
            p,
            self.plan.mask_profile,
        )
        .map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }
    /// Limit the next frame from this session's independently validated header and plan.
    pub fn frame_limit(
        &self,
        l: &layout::Layout,
        event: Event,
        codec: codec::ProofCodec,
    ) -> Result<usize, Error> {
        frame_limits::event_limit(l, self.plan, self.header, event, codec)
    }
    pub fn verified_events(&self) -> usize {
        self.next
    }
    /// Forks only the current public verifier bookkeeping for live negative
    /// tests. The caller must reach a prefix through the ordinary verification
    /// methods; this cannot advance a session or restore one from receipts.
    /// No prover state, witness values or hiding allocations are held here.
    #[cfg(any(test, feature = "tiny-transformer-negative-tests"))]
    pub fn fork_for_negative_test(&self) -> Result<Self, Error> {
        if self.poisoned {
            return Err(Error::Order);
        }
        Ok(Self {
            header: self.header,
            plan: self.plan,
            census: self.census.clone(),
            next: self.next,
            poisoned: self.poisoned,
        })
    }
    pub fn finish_inventory(self) -> Result<InventoryReport, Error> {
        if self.poisoned || self.next != self.plan.events.len() {
            return Err(Error::Incomplete);
        }
        self.census.finish(self.plan, self.next)
    }
}

#[cfg(test)]
mod accounting_tests {
    use super::*;
    fn root(id: usize) -> Root {
        let mut d = [0xaa; 32];
        d[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
        Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding(d, true),
        }
    }
    fn response(id: usize) -> pcs::Response {
        pcs::Response {
            mask_root: root(id).commitment.root,
            blended: vec![],
            code_blind_root: root(id + 1).commitment.root,
            code_test: vec![],
            queries: vec![],
        }
    }
    fn finish_fixture(expected: usize, endpoint: usize, internal: usize) -> (Plan, Census) {
        // Synthetic bookkeeping only. This deliberately tiny Plan cannot
        // authorize a package and no empty response is accepted as a proof.
        let plan = Plan {
            mask_profile: gkr::MaskProfile::SeparateV1,
            fp32_lowering: super::super::fp32_graph::Fp32Lowering::IndependentV1,
            packet_planner: layout::PacketPlanner::ConservativeV1,
            lookup_profile: argument::LookupProfile::FractionTree(gkr::MaskProfile::SeparateV1),
            native_opening_mode: pcs::OpeningMode::Paths,
            step: tiny::ExecutionStep::Fresh,
            graph_sha256: [1; 32],
            layout_sha256: [2; 32],
            helpers: vec![],
            joins: vec![],
            events: vec![],
            expected_openings: vec![expected],
            canonical_digest: [3; 32],
        };
        let mut census = Census {
            mask_profile: gkr::MaskProfile::SeparateV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: vec![],
        };
        for (r, slot, openings) in [(root(1), Some(0), endpoint), (root(2), None, internal)] {
            census.allocate(&r, slot).unwrap();
            census
                .accounts
                .get_mut(&r.commitment.root)
                .unwrap()
                .openings = openings;
        }
        (plan, census)
    }
    #[test]
    fn finish_with_extra_accepts_exact_positive_lifetime_charges() {
        let (plan, census) = finish_fixture(1, 2, 1);
        let report = census.finish_with_extra(&plan, 9, &[1]).unwrap();
        assert_eq!(report.endpoint_roots, 1);
        assert_eq!(report.tensor_roots, 2);
        assert_eq!(report.native_openings, 3);
        assert_eq!(report.verified_events, 9);
    }
    #[test]
    fn finish_with_extra_rejects_zero_or_over_budget_accounts() {
        for (expected, endpoint, internal, extra) in [
            (1, 0, 1, 0),
            (1, 1, 0, 0),
            (pcs::MAX_NATIVE_OPENINGS, pcs::MAX_NATIVE_OPENINGS + 1, 1, 1),
            (1, 1, pcs::MAX_NATIVE_OPENINGS + 1, 0),
        ] {
            let (plan, census) = finish_fixture(expected, endpoint, internal);
            assert_eq!(
                census.finish_with_extra(&plan, 0, &[extra]),
                Err(Error::Budget)
            );
        }
    }
    #[test]
    fn finish_with_extra_rejects_missing_and_excess_endpoint_charges() {
        for (endpoint, extra) in [(1, 1), (2, 0)] {
            let (plan, census) = finish_fixture(1, endpoint, 1);
            assert_eq!(
                census.finish_with_extra(&plan, 0, &[extra]),
                Err(Error::Incomplete)
            );
        }
        let (plan, census) = finish_fixture(1, 1, 1);
        assert_eq!(census.finish_with_extra(&plan, 0, &[]), Err(Error::Plan));
    }
    #[cfg(any(test, feature = "tiny-transformer-negative-tests"))]
    fn fork_fixture() -> (tiny::Statement, Plan, Header) {
        // Synthetic public roots test bookkeeping only. No proof is supplied,
        // no event advances, and neither session can finish its inventory.
        let recipe = crate::private_training::tiny_transformer_model_graph::recipe().unwrap();
        let layout = layout::plan(&recipe).unwrap();
        let plan = Plan::from_layout(&layout).unwrap();
        let expected =
            tiny::statement_with_roots([0x79; 32], &(0..35).map(root).collect::<Vec<_>>()).unwrap();
        let header = Header::new(
            &expected,
            &plan,
            (35..35 + plan.helpers.len()).map(root).collect(),
        )
        .unwrap();
        (expected, plan, header)
    }
    #[test]
    fn negative_test_fork_copies_metadata_independently_without_advancing() {
        let (expected, plan, header) = fork_fixture();
        let original = Coordinator::new(&expected, &header, &plan).unwrap();
        let mut fork = original.fork_for_negative_test().unwrap();
        assert!(std::ptr::eq(original.header, fork.header));
        assert!(std::ptr::eq(original.plan, fork.plan));
        assert_eq!(original.verified_events(), 0);
        assert_eq!(fork.verified_events(), 0);
        assert_eq!(original.census.accounts.len(), fork.census.accounts.len());
        assert_eq!(original.census.digests, fork.census.digests);

        // A structural accounting mutation is deliberately not a proof or a
        // successful event. It must change only the fork's owned collections.
        let endpoint = root(0);
        fork.census
            .opening(
                &[endpoint.clone()],
                &pcs::Proof {
                    responses: vec![response(1000)],
                },
            )
            .unwrap();
        assert_eq!(fork.census.accounts[&endpoint.commitment.root].openings, 1);
        assert_eq!(
            original.census.accounts[&endpoint.commitment.root].openings,
            0
        );
        assert_eq!(fork.census.masks, 2);
        assert_eq!(original.census.masks, 0);
        assert!(fork.census.digests.contains(&root(1000).commitment.root));
        assert!(
            !original
                .census
                .digests
                .contains(&root(1000).commitment.root)
        );
        assert_eq!(fork.verified_events(), 0);
        assert!(fork.finish_inventory().is_err());
        assert!(original.finish_inventory().is_err());
    }
    #[test]
    fn negative_test_fork_refuses_poisoned_sessions_and_preserves_the_original() {
        let (expected, plan, header) = fork_fixture();
        let original = Coordinator::new(&expected, &header, &plan).unwrap();
        let mut fork = original.fork_for_negative_test().unwrap();
        let empty = join::Proof {
            opening: pcs::Proof { responses: vec![] },
        };
        // WordJoin0 is out of order before Input0, so no proof is verified.
        assert_eq!(fork.verify_join(0, &empty), Err(Error::Order));
        assert!(matches!(fork.fork_for_negative_test(), Err(Error::Order)));
        assert_eq!(fork.verified_events(), 0);
        assert!(fork.finish_inventory().is_err());
        assert_eq!(original.verified_events(), 0);
        assert!(original.fork_for_negative_test().is_ok());
        assert!(original.finish_inventory().is_err());
    }
    #[test]
    fn actual_native_occurrences_include_shared_witness_and_repeated_port_views() {
        // Structural budget test only: these empty responses are not proofs.
        let mut c = Census {
            mask_profile: gkr::MaskProfile::SeparateV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        };
        let r = root(1);
        c.allocate(&r, None).unwrap();
        for i in 0..5 {
            c.opening(
                &[r.clone()],
                &pcs::Proof {
                    responses: vec![response(10 + 2 * i)],
                },
            )
            .unwrap();
        }
        assert_eq!(c.accounts[&r.commitment.root].openings, 5);
        assert!(
            c.opening(
                &[r.clone()],
                &pcs::Proof {
                    responses: vec![response(30)]
                }
            )
            .is_err()
        );
        let mut c = Census {
            mask_profile: gkr::MaskProfile::SeparateV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        };
        c.allocate(&r, None).unwrap();
        c.opening(
            &[r.clone(), r.clone()],
            &pcs::Proof {
                responses: vec![response(40), response(42)],
            },
        )
        .unwrap();
        assert_eq!(c.accounts[&r.commitment.root].openings, 2);
        let mut relabelled = r.clone();
        relabelled.variables = 16;
        assert!(
            c.opening(
                &[relabelled],
                &pcs::Proof {
                    responses: vec![response(44)]
                }
            )
            .is_err()
        );
    }
    #[test]
    fn masking_allocations_cannot_alias_reserved_future_or_prior_helper_roots() {
        let mut c = Census {
            mask_profile: gkr::MaskProfile::SeparateV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        };
        let a = root(1);
        let future = root(2);
        c.allocate(&a, None).unwrap();
        c.allocate(&future, Some(0)).unwrap();
        let mut bad = response(10);
        bad.mask_root = future.commitment.root;
        assert!(
            c.opening(
                &[a.clone()],
                &pcs::Proof {
                    responses: vec![bad]
                }
            )
            .is_err()
        );
        let mut c = Census {
            mask_profile: gkr::MaskProfile::SeparateV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        };
        c.allocate(&a, None).unwrap();
        c.opening(
            &[a.clone()],
            &pcs::Proof {
                responses: vec![response(20)],
            },
        )
        .unwrap();
        assert!(c.allocate(&root(20), None).is_err());
        assert!(
            c.opening(
                &[a],
                &pcs::Proof {
                    responses: vec![response(20)]
                }
            )
            .is_err()
        );
    }

    #[test]
    fn packed_plan_binds_profile_without_changing_numerical_layout_or_separate_default() {
        let recipe = crate::private_training::tiny_transformer_model_graph::recipe().unwrap();
        let l = layout::plan(&recipe).unwrap();
        let separate = Plan::from_layout(&l).unwrap();
        let explicit = Plan::from_layout_with_profile(&l, gkr::MaskProfile::SeparateV1).unwrap();
        let packed = Plan::from_layout_with_profile(&l, gkr::MaskProfile::PackedV1).unwrap();
        assert_eq!(separate.digest(), explicit.digest());
        assert_ne!(separate.digest(), packed.digest());
        assert_eq!(separate.graph_sha256, packed.graph_sha256);
        assert_eq!(separate.layout_sha256, packed.layout_sha256);
        assert_eq!(separate.events, packed.events);
        assert_eq!(separate.expected_openings, packed.expected_openings);
        let mut changed = separate.clone();
        changed.mask_profile = gkr::MaskProfile::PackedV1;
        assert_eq!(changed.validate(), Err(Error::Plan));

        let expected =
            tiny::statement_with_roots([0x79; 32], &(0..35).map(root).collect::<Vec<_>>()).unwrap();
        let helpers = (35..35 + separate.helpers.len())
            .map(root)
            .collect::<Vec<_>>();
        let a = Header::new(&expected, &separate, helpers.clone()).unwrap();
        let b = Header::new(&expected, &packed, helpers).unwrap();
        assert!(Header::from_bytes(&b.to_bytes(), &expected, &packed).is_ok());
        assert!(Header::from_bytes(&a.to_bytes(), &expected, &packed).is_err());
        assert!(Header::from_bytes(&b.to_bytes(), &expected, &separate).is_err());
        for event in [Event::Input(0), Event::WordJoin(0), Event::Arithmetic(0)] {
            assert_ne!(
                event_context(&a, &separate, event).unwrap(),
                event_context(&b, &packed, event).unwrap()
            );
        }
    }

    fn packed_relation_fixture(id: usize) -> gkr::RelationProof {
        use crate::goldilocks::Goldilocks2 as E;
        use ark_ff::Zero;
        let r = root(id);
        gkr::RelationProof {
            algebra: r.clone(),
            additive: r,
            mask_sum: E::zero(),
            mask_sum_open: pcs::Proof { responses: vec![] },
            sumcheck: crate::adamw_native_sumcheck::Proof { rounds: vec![] },
            masked_values: [E::zero(); 6],
            additive_at: E::zero(),
            terminal_open: pcs::Proof { responses: vec![] },
        }
    }

    #[test]
    fn packed_relation_inventory_has_one_allocation_and_exactly_two_physical_openings() {
        // Synthetic accounting fixtures only; empty polynomial/response bodies
        // below are never passed to a cryptographic verifier or accepted as proofs.
        for used in [0, 1, 2, 3, 5] {
            let (mut plan, mut c) = finish_fixture(1, 1, 1);
            plan.mask_profile = gkr::MaskProfile::PackedV1;
            c.mask_profile = gkr::MaskProfile::PackedV1;
            let relation = packed_relation_fixture(1000);
            let before = c.accounts.len();
            c.allocate_relation(&relation).unwrap();
            assert_eq!(c.accounts.len(), before + 1);
            for i in 0..used {
                c.opening(
                    &[relation.algebra.clone()],
                    &pcs::Proof {
                        responses: vec![response(2000 + 2 * i)],
                    },
                )
                .unwrap();
            }
            let result = c.finish_with_extra(&plan, 0, &[0]);
            if used == 2 {
                assert!(result.is_ok());
            } else {
                assert!(result.is_err());
            }
        }
        let (_, mut c) = finish_fixture(1, 1, 1);
        c.mask_profile = gkr::MaskProfile::PackedV1;
        let mut relation = packed_relation_fixture(1000);
        relation.additive.variables += 1;
        assert_eq!(c.allocate_relation(&relation), Err(Error::Root));
        let (_, mut c) = finish_fixture(1, 1, 1);
        c.mask_profile = gkr::MaskProfile::PackedV1;
        assert_eq!(
            c.allocate_relation(&packed_relation_fixture(1)),
            Err(Error::Root)
        );
        let (_, mut c) = finish_fixture(1, 1, 1);
        assert_eq!(
            c.allocate_relation(&packed_relation_fixture(1000)),
            Err(Error::Root)
        );
    }

    #[test]
    fn packed_relation_opening_walker_rejects_duplicate_or_missing_terminal_occurrences() {
        for responses in [1, 2, 3] {
            let (_, mut c) = finish_fixture(1, 1, 1);
            c.mask_profile = gkr::MaskProfile::PackedV1;
            let mut p = packed_relation_fixture(1000);
            c.allocate_relation(&p).unwrap();
            p.mask_sum_open.responses = vec![response(2000)];
            p.terminal_open.responses = (0..responses).map(|i| response(2010 + 2 * i)).collect();
            let result = c.relation_openings(vec![root(1)], &p);
            assert_eq!(result.is_ok(), responses == 2);
            if responses == 2 {
                assert_eq!(c.accounts[&p.algebra.commitment.root].openings, 2);
                assert_eq!(c.accounts.len(), 3);
            }
        }
    }
}

/// Exactly two steps with a cryptographically checked checkpoint handoff.
#[path = "tiny_transformer_package/carried.rs"]
pub mod carried;

#[path = "tiny_transformer_package/registered.rs"]
mod registered;
pub use registered::audit_argument_packet_openings_with_options;

#[path = "tiny_transformer_package/concurrent_audit.rs"]
pub mod concurrent_audit;
