//! Exact-event, bounded-memory Graph proof execution. Limits and the expected
//! recipe/anchors are verifier-owned. No full proof list is retained. A final
//! receipt exists only after every scheduled event and physical EOF succeeds.
use super::*;
use crate::private_training::tiny_transformer_package::frame_limits;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_total_bytes: u64,
    pub max_events: usize,
}
#[derive(Clone, Debug)]
pub struct Preflight {
    pub events: usize,
    pub zero_responses: usize,
    pub maximum_frame_bytes: usize,
    pub total_bound: u64,
    pub arithmetic_bounds: Vec<usize>,
}
fn tree_stats(n: usize) -> Result<(usize, usize), String> {
    if n == 0 {
        return Ok((0, 0));
    }
    if n > 65536 {
        return Err("view consumer cap".into());
    }
    if n == 1 {
        return Ok((0, 0));
    }
    let width = n.div_ceil(4);
    let mut internal = 1;
    let mut children = 0;
    for a in (0..n).step_by(width) {
        let (i, c) = tree_stats(width.min(n - a))?;
        internal += i;
        children += c + 1;
    }
    Ok((internal, children))
}
pub fn joint_bound(roots: usize) -> Result<usize, String> {
    if roots == 0 || roots > pcs::MAX_ROOTS {
        return Err("joint frame roots".into());
    }
    let root = Root {
        variables: 15,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding([0; 32], true),
    };
    let (rows, columns, encoded, pad) = pcs::geometry(&root).map_err(|_| "joint frame geometry")?;
    let depth = encoded.trailing_zeros() as u128;
    let q = pcs::QUERIES as u128;
    // The old fully expanded paths, plus compact dictionary indices, upper-bound
    // pathless positional frontiers; explicit bundle fields add24 bytes/root.
    let response = 88
        + 32 * (columns + pad) as u128
        + q * (104 + 8 * rows as u128 + 96 * depth)
        + 8
        + 6 * q * depth
        + 24;
    usize::try_from(128 + roots as u128 * response).map_err(|_| "joint frame bound".into())
}
/// Exact public traversal of retained view copies. No commitments, Programs or
/// private values are constructed. A source owner has at most64 retained roots;
/// scratch pages and one local arithmetic port allocation are separately counted.
pub fn retained_view_bound(s: &Statement, schedule: &Schedule) -> Result<usize, String> {
    if s.rolling_views()? {
        let base = 64 + s.graph.nodes.len().div_ceil(ROW) + 1;
        let mut next = vec![0usize; schedule.consumers.len()];
        let mut pending = 0usize;
        let mut peak = base;
        for keys in schedule
            .anchor_batches
            .iter()
            .map(|b| &b.pools)
            .chain(schedule.arithmetic_pools.iter())
        {
            let mut held = 0;
            for &pool in keys {
                let n = schedule.consumers[pool];
                if n == 0 || n > 65536 || next[pool] >= n {
                    return Err("rolling view consumer census".into());
                }
                if n > 1 {
                    if next[pool] + 1 < n {
                        pending += 2;
                        peak = peak.max(base + pending + held);
                        if next[pool] > 0 {
                            pending -= 1;
                        }
                    }
                    pending = pending.checked_sub(1).ok_or("rolling retained leaf")?;
                    held += 1;
                }
                next[pool] += 1;
                peak = peak.max(base + pending + held);
            }
        }
        if pending != 0 || next != schedule.consumers {
            return Err("rolling retained final census".into());
        }
        return Ok(peak);
    }
    #[derive(Default)]
    struct Counter {
        next: usize,
        expanded: BTreeSet<(usize, usize)>,
    }
    let mut counters = (0..schedule.consumers.len())
        .map(|_| Counter::default())
        .collect::<Vec<_>>();
    let base = 64 + s.graph.nodes.len().div_ceil(ROW) + 1;
    let mut pending = 0usize;
    let mut peak = base;
    for keys in schedule
        .anchor_batches
        .iter()
        .map(|b| &b.pools)
        .chain(schedule.arithmetic_pools.iter())
    {
        let mut held = 0usize;
        for &pool in keys {
            let all = schedule.consumers[pool];
            if all == 0 || all > 65536 {
                return Err("view consumer admission".into());
            }
            let c = &mut counters[pool];
            if c.next >= all {
                return Err("retained-view consumer census".into());
            }
            let (mut start, mut n) = (0usize, all);
            let mut root = true;
            while n > 1 {
                let width = n.div_ceil(4);
                let children = n.div_ceil(width);
                if c.expanded.insert((start, n)) {
                    pending = pending
                        .checked_add(children)
                        .ok_or("retained-view census overflow")?;
                    peak = peak.max(base + pending + held);
                    if !root {
                        pending = pending
                            .checked_sub(1)
                            .ok_or("retained-view parent census")?;
                    }
                }
                let group = (c.next - start) / width;
                let offset = group * width;
                start += offset;
                n = width.min(n - offset);
                root = false;
            }
            if all > 1 {
                pending = pending.checked_sub(1).ok_or("retained-view leaf census")?;
                held += 1;
            }
            c.next += 1;
            peak = peak.max(base + pending + held);
        }
    }
    if pending != 0
        || counters
            .iter()
            .zip(&schedule.consumers)
            .any(|(c, &n)| c.next != n)
    {
        return Err("retained-view final census".into());
    }
    Ok(peak)
}
pub fn admit(s: &Statement, schedule: &Schedule, limits: &Limits) -> Result<Preflight, String> {
    if limits.max_events == 0
        || limits.max_events > 1 << 20
        || limits.max_total_bytes == 0
        || limits.max_total_bytes
            > if s.training_aggregate {
                1u64 << 41
            } else {
                1u64 << 40
            }
    {
        return Err("trusted streaming limits".into());
    }
    let retained_allocations = retained_view_bound(s, schedule)?;
    if retained_allocations > 256 {
        return Err("streaming retained-view allocation budget before allocation".into());
    }
    let mut expansions = 0usize;
    let mut view_responses = 0usize;
    for &n in &schedule.consumers {
        let (i, c) = if s.rolling_views()? && n > 1 {
            (n - 1, 2 * (n - 1))
        } else {
            tree_stats(n)?
        };
        expansions = expansions.checked_add(i).ok_or("event census overflow")?;
        view_responses = view_responses
            .checked_add(i + c)
            .ok_or("response census overflow")?;
    }
    let events = expansions
        .checked_add(schedule.anchor_batches.len())
        .and_then(|n| n.checked_add(s.plan.parts.len()))
        .ok_or("event census overflow")?;
    if events > limits.max_events {
        return Err("streaming event budget before allocation".into());
    }
    let mut total = 65552u128;
    let mut maximum_frame = 0usize;
    let mut arithmetic_bounds = Vec::new();
    let mut zero_responses = view_responses;
    total += view_responses as u128 * joint_bound(1)? as u128;
    maximum_frame = maximum_frame.max(joint_bound(5)? + 65560);
    for b in &schedule.anchor_batches {
        let n = b.pools.len();
        zero_responses += n;
        let bound = joint_bound(n)?;
        total += bound as u128;
        maximum_frame = maximum_frame.max(bound + 65560);
    }
    for (p, keys) in s.plan.parts.iter().zip(&schedule.arithmetic_pools) {
        let a =
            frame_limits::argument_limit_with_options(p.estimated, &[p.ports.len() + 1], options())
                .map_err(|_| "arithmetic public frame bound")?;
        let j = joint_bound(keys.len() + 1)?;
        if a > super::super::MAX_PROOF_BYTES {
            return Err("single arithmetic frame cap".into());
        }
        zero_responses += keys.len() + 1;
        arithmetic_bounds.push(a);
        total += a as u128 + j as u128;
        maximum_frame = maximum_frame.max(
            a.checked_add(j)
                .and_then(|n| n.checked_add(65560))
                .ok_or("frame overflow")?,
        );
    }
    total += events as u128 * (65536 + 24);
    let total_bound = u64::try_from(total).map_err(|_| "aggregate frame bound")?;
    if total_bound > limits.max_total_bytes {
        return Err(format!(
            "streaming aggregate byte budget before allocation: required={total_bound} limit={} events={events} arithmetic={} anchor_batches={} originals={} scratch_pages={} view_expansions={expansions} retained_allocations={retained_allocations} maximum_frame_bytes={maximum_frame} zero_responses={zero_responses}",
            limits.max_total_bytes,
            s.plan.parts.len(),
            schedule.anchor_batches.len(),
            s.originals.len(),
            s.graph.nodes.len().div_ceil(ROW)
        ));
    }
    Ok(Preflight {
        events,
        zero_responses,
        maximum_frame_bytes: maximum_frame,
        total_bound,
        arithmetic_bounds,
    })
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Requirement {
    View { pool: usize, node: usize },
    Anchor { batch: usize },
    Arithmetic { part: usize },
    Done,
}
pub struct Verifier<'a> {
    s: &'a Statement,
    schedule: Schedule,
    context: Vec<u8>,
    pools: Vec<Option<views::Verifier>>,
    census: Census,
    task: usize,
    key: usize,
    leaves: Vec<Root>,
    pub preflight: Preflight,
    pub consumed: usize,
    poisoned: bool,
}
impl<'a> Verifier<'a> {
    pub fn new(s: &'a Statement, scratch: &[Root]) -> Result<Self, String> {
        let schedule = s.schedule()?;
        let limits = s.streaming.as_ref().ok_or("streaming statement required")?;
        let preflight = admit(s, &schedule, limits)?;
        let context = s.context(scratch)?;
        let mut census = Census::default();
        census.reserve(super::super::unhex(&sha(&canonical(&s.public_json()?)?))?)?;
        for o in &s.originals {
            census.allocate(&o.root, true)?;
        }
        for r in scratch {
            if r.variables != 15 {
                return Err("streaming scratch geometry".into());
            }
            census.allocate(r, false)?;
        }
        let sources = s
            .originals
            .iter()
            .map(|o| o.root.clone())
            .chain(scratch.iter().cloned());
        let pools = sources
            .zip(&schedule.consumers)
            .enumerate()
            .map(|(i, (root, &n))| {
                if n == 0 {
                    Ok(None)
                } else {
                    (if s.rolling_views()? {
                        views::Verifier::new_rolling(&context, i, root, n)
                    } else {
                        views::Verifier::new(&context, i, root, n)
                    })
                    .map(Some)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            s,
            schedule,
            context,
            pools,
            census,
            task: 0,
            key: 0,
            leaves: Vec::new(),
            preflight,
            consumed: 0,
            poisoned: false,
        })
    }
    pub fn view_fanout(&self, pool: usize, node: usize) -> Result<usize, String> {
        Ok(self
            .pools
            .get(pool)
            .and_then(Option::as_ref)
            .and_then(|p| p.plan.get(node))
            .ok_or("view frame geometry")?
            .children
            .len())
    }
    pub fn anchor_roots(&self, batch: usize) -> Result<usize, String> {
        Ok(self
            .schedule
            .anchor_batches
            .get(batch)
            .ok_or("anchor frame")?
            .pools
            .len())
    }
    pub fn arithmetic_roots(&self, part: usize) -> Result<usize, String> {
        Ok(self
            .schedule
            .arithmetic_pools
            .get(part)
            .ok_or("arithmetic frame")?
            .len()
            + 1)
    }
    fn keys(&self) -> Option<&[usize]> {
        if self.task < self.schedule.anchor_batches.len() {
            Some(&self.schedule.anchor_batches[self.task].pools)
        } else {
            self.schedule
                .arithmetic_pools
                .get(self.task - self.schedule.anchor_batches.len())
                .map(Vec::as_slice)
        }
    }
    pub fn requirement(&mut self) -> Result<Requirement, String> {
        loop {
            let Some(keys) = self.keys() else {
                return Ok(Requirement::Done);
            };
            if self.key == keys.len() {
                return Ok(if self.task < self.schedule.anchor_batches.len() {
                    Requirement::Anchor { batch: self.task }
                } else {
                    Requirement::Arithmetic {
                        part: self.task - self.schedule.anchor_batches.len(),
                    }
                });
            }
            let pool = keys[self.key];
            let v = self.pools[pool]
                .as_mut()
                .ok_or("scheduled streaming pool")?;
            let path = v.path(v.next)?;
            for &node in path.iter().take(path.len() - 1) {
                if v.plan[node].children.iter().all(|&c| v.roots[c].is_none()) {
                    return Ok(Requirement::View { pool, node });
                }
            }
            let r = v.roots[*path.last().unwrap()]
                .clone()
                .ok_or("streaming leaf")?;
            v.next += 1;
            self.leaves.push(r);
            self.key += 1;
        }
    }
    /// Returns the actual verified native root list for canonical frame encoding.
    pub fn consume(&mut self, event: &Event) -> Result<Vec<Root>, String> {
        if self.poisoned {
            return Err("poisoned streamed verifier".into());
        }
        self.poisoned = true;
        let result = self.consume_inner(event);
        if result.is_ok() {
            self.poisoned = false;
        }
        result
    }
    fn consume_inner(&mut self, event: &Event) -> Result<Vec<Root>, String> {
        let need = self.requirement()?;
        if self.consumed >= self.preflight.events {
            return Err("extra streaming event".into());
        }
        let roots = match (need, event) {
            (
                Requirement::View { pool, node },
                Event::View {
                    pool: p,
                    expansion: e,
                },
            ) if pool == *p && node == e.node => {
                let v = self.pools[pool].as_mut().ok_or("view pool")?;
                let parent = v.roots[node].clone().ok_or("view parent")?;
                for r in &e.children {
                    self.census.allocate(r, false)?;
                }
                v.expand(e)?;
                let mut roots = vec![parent];
                roots.extend(e.children.clone());
                self.census.native(&roots, &e.proof.data)?;
                roots
            }
            (Requirement::Anchor { batch }, Event::Anchor { batch: b, proof }) if batch == *b => {
                let keys = &self.schedule.anchor_batches[batch].pools;
                let (forms, ctx, mut t) = super::anchor_statement_approved(
                    self.s,
                    &self.schedule,
                    batch,
                    keys,
                    &self.leaves,
                    &self.context,
                )?;
                pcs::multiproof::verify(&self.leaves, &forms, E::zero(), &ctx, proof, &mut t)
                    .map_err(|_| "streaming original anchor equality")?;
                self.census.native(&self.leaves, &proof.data)?;
                let roots = std::mem::take(&mut self.leaves);
                self.task += 1;
                self.key = 0;
                roots
            }
            (
                Requirement::Arithmetic { part },
                Event::Arithmetic {
                    part: p,
                    local,
                    proof,
                    join,
                },
            ) if part == *p => {
                if local.variables != 15 {
                    return Err("local stream geometry".into());
                }
                self.census.allocate(local, false)?;
                let (compiled, wires) = self.s.compile_packet(part, &self.s.controls)?;
                let mut ports = vec![0];
                ports.extend(wires);
                let groups = vec![("approved-graph-packet-ports".into(), ports)];
                self.census.reserve(compiled.program.digest())?;
                let ctx = super::arithmetic_context(&self.context, part, local, &compiled.program)?;
                options()
                    .verify_argument(&compiled.program, &groups, &[local.clone()], &ctx, proof)
                    .map_err(|_| "streaming arithmetic verification")?;
                self.census
                    .arithmetic(&compiled.program, &groups, local, proof)?;
                let keys = &self.schedule.arithmetic_pools[part];
                let (roots, forms, jctx, mut t) = super::arithmetic_statement_approved(
                    self.s,
                    &self.schedule,
                    part,
                    keys,
                    &self.leaves,
                    local,
                    &self.context,
                )?;
                pcs::multiproof::verify(&roots, &forms, E::zero(), &jctx, join, &mut t)
                    .map_err(|_| "streaming arithmetic-port equality")?;
                self.census.native(&roots, &join.data)?;
                self.leaves.clear();
                self.task += 1;
                self.key = 0;
                roots
            }
            _ => return Err("streaming event inventory/order".into()),
        };
        self.consumed += 1;
        Ok(roots)
    }
    pub fn finish(mut self) -> Result<Value, String> {
        if self.poisoned {
            return Err("poisoned streamed verifier".into());
        }
        if self.requirement() != Ok(Requirement::Done) || self.consumed != self.preflight.events {
            return Err("incomplete streaming inventory".into());
        }
        for p in self.pools.iter().flatten() {
            p.finish()?;
        }
        let mut r = self.census.receipt();
        r["schema"] = json!("deepseek-approved-graph-stream-receipt-v1");
        r["scope"] = json!(if self.s.is_machine() {
            "bounded-approved-recipe-bundle"
        } else if self.s.is_hybrid() {
            "bounded-approved-hybrid"
        } else {
            "bounded-approved-graph"
        });
        r["verified"] = json!(true);
        r["anchors_verified"] = json!(self.s.anchors.len());
        r["arithmetic_packets_verified"] = json!(self.s.plan.parts.len());
        r["events_verified"] = json!(self.consumed);
        r["public_aggregate_byte_bound"] = json!(self.preflight.total_bound);
        r["all_trace_verified"] = json!(false);
        r["raw_code_and_i64_capture_bridge_verified"] = json!(false);
        r["whole_training_verified"] = json!(false);
        r["full_step_verified"] = json!(false);
        r["whole_chain_verified"] = json!(false);
        Ok(r)
    }
}

#[cfg(test)]
mod tests;
