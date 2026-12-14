//! Lazy native tree execution: at most four retained children per tree depth.
use ark_ff::Zero;
use std::collections::{BTreeMap, BTreeSet};
use zkml_proto::adamw_native_private_pcs::{self as native, FreshCommitment};
use zkml_reduction::{
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
    private_training::deepseek_trace_binding::{
        planner::view_tree,
        views::{self, Expansion},
    },
};
pub enum Leaf<'a> {
    Original(&'a FreshCommitment),
    Fresh(FreshCommitment),
}
impl Leaf<'_> {
    pub fn state(&self) -> &FreshCommitment {
        match self {
            Self::Original(s) => s,
            Self::Fresh(s) => s,
        }
    }
}
pub struct Pool<'a> {
    source: &'a FreshCommitment,
    values: Vec<B>,
    plan: Vec<zkml_reduction::private_training::deepseek_trace_binding::planner::ViewNode>,
    states: BTreeMap<usize, FreshCommitment>,
    expanded: BTreeSet<usize>,
    next: usize,
    consumers: usize,
    pool: usize,
    context: Vec<u8>,
    rolling: bool,
}
impl<'a> Pool<'a> {
    pub fn new(
        context: &[u8],
        pool: usize,
        source: &'a FreshCommitment,
        first_row: &[B],
        consumers: usize,
    ) -> Result<Self, String> {
        if first_row.len() > 1 << 14 || source.public_root().variables != 15 {
            return Err("view source first-row geometry".into());
        }
        let mut values = first_row.to_vec();
        values.resize(1 << 14, B::zero());
        Ok(Self {
            source,
            values,
            plan: view_tree(consumers)?,
            states: BTreeMap::new(),
            expanded: BTreeSet::new(),
            next: 0,
            consumers,
            pool,
            context: context.to_vec(),
            rolling: false,
        })
    }
    pub fn new_rolling(
        context: &[u8],
        pool: usize,
        source: &'a FreshCommitment,
        first_row: &[B],
        consumers: usize,
    ) -> Result<Self, String> {
        let mut p = Self::new(context, pool, source, first_row, consumers)?;
        p.plan = zkml_reduction::private_training::deepseek_trace_binding::planner::view_chain(
            consumers,
        )?;
        p.rolling = true;
        Ok(p)
    }
    pub fn take(&mut self) -> Result<(Leaf<'a>, Vec<Expansion>), String> {
        let mut events = Vec::new();
        let leaf = self.take_with(|e| {
            events.push(e);
            Ok(())
        })?;
        Ok((leaf, events))
    }
    pub fn take_with(
        &mut self,
        mut emit: impl FnMut(Expansion) -> Result<(), String>,
    ) -> Result<Leaf<'a>, String> {
        if self.next >= self.consumers {
            return Err("view consumer EOF".into());
        }
        let (leaf, path) = if self.rolling {
            if self.consumers == 1 {
                (0, vec![0])
            } else if self.next + 1 == self.consumers {
                (
                    2 * self.consumers - 2,
                    vec![2 * (self.consumers - 2), 2 * self.consumers - 2],
                )
            } else {
                (2 * self.next + 1, vec![2 * self.next, 2 * self.next + 1])
            }
        } else {
            let leaf = self
                .plan
                .iter()
                .position(|n| n.consumer == Some(self.next))
                .ok_or("view consumer")?;
            let mut path = vec![leaf];
            let mut n = leaf;
            while let Some(p) = self.plan[n].parent {
                path.push(p);
                n = p;
            }
            path.reverse();
            (leaf, path)
        };
        for &node in path.iter().take(path.len() - 1) {
            if !self.expanded.contains(&node) {
                // A parent is consumed once for expansion and then dropped. A live sibling
                // subtree remains retained until its own next public consumer is requested.
                let parent = if node == 0 {
                    self.source
                } else {
                    self.states.get(&node).ok_or("retained view parent")?
                };
                let mut fresh = Vec::new();
                for _ in &self.plan[node].children {
                    fresh.push(
                        FreshCommitment::commit(&self.values)
                            .map_err(|_| "fresh view allocation")?,
                    );
                }
                let children = fresh
                    .iter()
                    .map(FreshCommitment::public_root)
                    .collect::<Vec<_>>();
                let (_, forms, ctx, mut t) = views::statement(
                    &self.context,
                    self.pool,
                    self.consumers,
                    node,
                    &parent.public_root(),
                    &children,
                )?;
                let mut states = vec![parent];
                states.extend(fresh.iter());
                let (claim, proof) = native::prove_multiproof(&states, &forms, &ctx, &mut t)
                    .map_err(|_| "native view copy")?;
                if claim != E::zero() {
                    return Err("nonzero view copy claim".into());
                }
                emit(Expansion {
                    node,
                    children,
                    proof,
                })?;
                self.expanded.insert(node);
                if node != 0 {
                    self.states.remove(&node);
                }
                for (&i, state) in self.plan[node].children.iter().zip(fresh) {
                    self.states.insert(i, state);
                }
            }
        }
        self.next += 1;
        let state = if leaf == 0 {
            Leaf::Original(self.source)
        } else {
            Leaf::Fresh(self.states.remove(&leaf).ok_or("retained view leaf")?)
        };
        Ok(state)
    }
    pub fn finish(&self) -> Result<(), String> {
        if self.next != self.consumers || !self.states.is_empty() {
            return Err("view pool incomplete".into());
        }
        Ok(())
    }
}
