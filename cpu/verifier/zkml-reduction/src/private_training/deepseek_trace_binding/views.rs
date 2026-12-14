//! Streaming equality-authenticated copies of ORIGINAL first-row words.
//! Four-way trees bound each physical root to at most two native responses.
//! Every child root is bound before the copy challenges. Future children are
//! fresh allocations, never a reset/recommit substituted for an original root.
use super::{
    canonical,
    planner::{ViewNode, view_tree},
    root_json,
};
use crate::{
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    goldilocks::{Goldilocks2 as E, challenge_goldilocks2, eq_weights},
    transcript::Transcript,
};
use ark_ff::Zero;
use serde_json::json;
#[derive(Clone)]
pub struct Expansion {
    pub node: usize,
    pub children: Vec<Root>,
    pub proof: pcs::multiproof::Proof,
}
pub fn statement(
    context: &[u8],
    pool: usize,
    consumers: usize,
    node: usize,
    parent: &Root,
    children: &[Root],
) -> Result<(Vec<Root>, Vec<Functional>, Vec<u8>, Transcript), String> {
    if children.is_empty() || children.len() > 4 {
        return Err("view fanout".into());
    }
    let mut roots = vec![parent.clone()];
    roots.extend_from_slice(children);
    for r in &roots {
        if r.variables != 15 || !r.commitment.hide {
            return Err("view geometry".into());
        }
        pcs::geometry(r).map_err(|_| "view geometry")?;
    }
    let mut ctx = b"DEEPSEEK-ORIGINAL-VIEW-TREE-v1\0".to_vec();
    ctx.extend_from_slice(context);
    ctx.extend(canonical(&json!({"pool":pool,"consumers":consumers,"node":node,"roots":roots.iter().map(root_json).collect::<Vec<_>>()}))?);
    let mut t = Transcript::new(b"DEEPSEEK-ORIGINAL-VIEW-COPY-v1");
    t.absorb_bytes(&ctx);
    let point = (0..14)
        .map(|_| challenge_goldilocks2(&mut t))
        .collect::<Vec<_>>();
    let w = eq_weights(&point);
    let mixes = children
        .iter()
        .map(|_| challenge_goldilocks2(&mut t))
        .collect::<Vec<_>>();
    let sum = mixes.iter().copied().fold(E::zero(), |a, b| a + b);
    let mut coeff = vec![w.iter().map(|&x| -sum * x).collect::<Vec<_>>()];
    coeff.extend(
        mixes
            .iter()
            .map(|&a| w.iter().map(|&x| a * x).collect::<Vec<_>>()),
    );
    let forms = roots
        .iter()
        .zip(coeff)
        .map(|(r, c)| pcs::coefficient_functional(r, &c).map_err(|_| "view functional"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((roots, forms, ctx, t))
}
/// Exact expected traversal. Call `take` in the public consumer order. Newly
/// encountered internal nodes require an authenticated expansion immediately.
pub struct Verifier {
    pub plan: Vec<ViewNode>,
    pub roots: Vec<Option<Root>>,
    pub next: usize,
    pub consumers: usize,
    pub pool: usize,
    pub context: Vec<u8>,
    rolling: bool,
}
impl Verifier {
    pub fn new(
        context: &[u8],
        pool: usize,
        source: Root,
        consumers: usize,
    ) -> Result<Self, String> {
        let plan = view_tree(consumers)?;
        let mut roots = vec![None; plan.len()];
        roots[0] = Some(source);
        Ok(Self {
            plan,
            roots,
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
        source: Root,
        consumers: usize,
    ) -> Result<Self, String> {
        let mut v = Self::new(context, pool, source.clone(), consumers)?;
        v.plan = super::planner::view_chain(consumers)?;
        v.roots = vec![None; v.plan.len()];
        v.roots[0] = Some(source);
        v.rolling = true;
        Ok(v)
    }
    pub fn path(&self, consumer: usize) -> Result<Vec<usize>, String> {
        if consumer != self.next {
            return Err("view consumer order".into());
        }
        if self.rolling {
            if self.consumers == 1 {
                return Ok(vec![0]);
            }
            return Ok(if consumer + 1 == self.consumers {
                vec![2 * (self.consumers - 2), 2 * self.consumers - 2]
            } else {
                vec![2 * consumer, 2 * consumer + 1]
            });
        }
        let leaf = self
            .plan
            .iter()
            .position(|n| n.consumer == Some(consumer))
            .ok_or("view leaf")?;
        let mut path = vec![leaf];
        let mut p = leaf;
        while let Some(parent) = self.plan[p].parent {
            path.push(parent);
            p = parent;
        }
        path.reverse();
        Ok(path)
    }
    pub fn expand(&mut self, e: &Expansion) -> Result<(), String> {
        let n = self.plan.get(e.node).ok_or("view expansion index")?;
        if n.children.is_empty()
            || n.children.len() != e.children.len()
            || n.children.iter().any(|&c| self.roots[c].is_some())
        {
            return Err("view expansion inventory".into());
        }
        let parent = self.roots[e.node].as_ref().ok_or("view parent")?;
        let (roots, forms, ctx, mut t) = statement(
            &self.context,
            self.pool,
            self.consumers,
            e.node,
            parent,
            &e.children,
        )?;
        pcs::multiproof::verify(&roots, &forms, E::zero(), &ctx, &e.proof, &mut t)
            .map_err(|_| "view equality verification")?;
        for (&i, r) in n.children.iter().zip(&e.children) {
            self.roots[i] = Some(r.clone());
        }
        Ok(())
    }
    pub fn take(
        &mut self,
        events: &mut impl Iterator<Item = Expansion>,
    ) -> Result<(Root, Vec<Expansion>), String> {
        let path = self.path(self.next)?;
        let mut used = Vec::new();
        for &n in path.iter().take(path.len() - 1) {
            if self.plan[n]
                .children
                .iter()
                .all(|&i| self.roots[i].is_none())
            {
                let e = events.next().ok_or("missing view expansion")?;
                if e.node != n {
                    return Err("noncanonical view expansion order".into());
                }
                self.expand(&e)?;
                used.push(e);
            }
        }
        let root = self.roots[*path.last().unwrap()]
            .clone()
            .ok_or("view leaf root")?;
        self.next += 1;
        Ok((root, used))
    }
    pub fn finish(&self) -> Result<(), String> {
        if self.next != self.consumers {
            return Err("missing view consumers".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_pcs::LigeroCommitment;
    fn source() -> Root {
        Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding([93; 32], true),
        }
    }
    #[test]
    fn canonical_view_path_and_capacity_rejections() {
        assert!(Verifier::new(b"unit", 0, source(), 0).is_err());
        assert!(Verifier::new(b"unit", 0, source(), 65537).is_err());
        let v = Verifier::new(b"unit", 0, source(), 17).unwrap();
        assert!(v.path(1).is_err());
        let path = v.path(0).unwrap();
        assert_eq!(path[0], 0);
        assert_eq!(v.plan[*path.last().unwrap()].consumer, Some(0));
        assert!(v.finish().is_err());
        assert!(statement(b"unit", 0, 2, 0, &source(), &[]).is_err());
    }
}
