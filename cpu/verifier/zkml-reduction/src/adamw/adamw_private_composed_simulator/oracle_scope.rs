//! Explicit test-only scope for unchanged outer coordinator/stream readers.
//! No environment switch, production entry point, unsafe pointer or global
//! cross-thread mutable state. The original oracle is restored on panic too.
use super::*;
use std::{cell::RefCell, rc::Rc};

thread_local! {
    static ACTIVE: RefCell<Option<Rc<RefCell<dyn pcs::MerkleOracle>>>> = RefCell::new(None);
}
struct Borrowed<'a>(&'a mut dyn pcs::MerkleOracle);
impl pcs::MerkleOracle for Borrowed<'_> {
    fn original_leaf(&mut self, c: &[B]) -> [u8; 32] {
        self.0.original_leaf(c)
    }
    fn mask_leaf(&mut self, v: &E, n: &[u8; pcs::MASK_NONCE_BYTES]) -> [u8; 32] {
        self.0.mask_leaf(v, n)
    }
    fn pair(&mut self, a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
        self.0.pair(a, b)
    }
}
pub(super) fn run<R>(oracle: &mut pcs_model::Oracle, callback: impl FnOnce() -> R) -> R {
    ACTIVE.with(|v| assert!(v.borrow().is_none(), "nested programmable model scope"));
    let original = std::mem::replace(oracle, pcs_model::Oracle::new(0));
    let owned = Rc::new(RefCell::new(original));
    let erased: Rc<RefCell<dyn pcs::MerkleOracle>> = owned.clone();
    ACTIVE.with(|v| *v.borrow_mut() = Some(erased));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(callback));
    ACTIVE.with(|v| {
        v.borrow_mut().take();
    });
    *oracle = Rc::try_unwrap(owned)
        .ok()
        .expect("test model oracle escaped its scope")
        .into_inner();
    match result {
        Ok(v) => v,
        Err(e) => std::panic::resume_unwind(e),
    }
}
pub(in crate::adamw::adamw_native_private_pcs) fn native(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &pcs::Proof,
    t: &mut Transcript,
) -> Option<Result<(), pcs::Error>> {
    let active = ACTIVE.with(|v| v.borrow().clone());
    active.map(|o| {
        let mut oracle = o.borrow_mut();
        let mut borrowed = Borrowed(&mut *oracle);
        pcs::verify_in_programmable_merkle_model(
            roots,
            forms,
            claim,
            context,
            proof,
            t,
            &mut borrowed,
        )
    })
}
pub(in crate::adamw::adamw_native_private_pcs) fn multiproof(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &pcs::Proof,
    frontiers: &[pcs::multiproof::Frontiers],
    t: &mut Transcript,
) -> Option<Result<pcs::multiproof::AuthenticationStats, pcs::Error>> {
    let active = ACTIVE.with(|v| v.borrow().clone());
    active.map(|o| {
        let mut oracle = o.borrow_mut();
        let mut borrowed = Borrowed(&mut *oracle);
        pcs::multiproof::verify_parts_in_programmable_merkle_model(
            roots,
            forms,
            claim,
            context,
            proof,
            frontiers,
            t,
            &mut borrowed,
        )?;
        let mut stats = pcs::multiproof::AuthenticationStats::default();
        for (root, response) in roots.iter().zip(&proof.responses) {
            let depth = pcs::geometry(root)?.2.trailing_zeros() as usize;
            let mut nodes = response
                .queries
                .iter()
                .map(|q| q.index)
                .collect::<BTreeSet<_>>();
            stats.responses += 1;
            stats.query_occurrences += response.queries.len();
            stats.leaf_hashes += 3 * nodes.len();
            stats.frontier_hashes += 3 * pcs::multiproof::frontier_positions(
                &response.queries.iter().map(|q| q.index).collect::<Vec<_>>(),
                1 << depth,
            )?
            .len();
            for _ in 0..depth {
                nodes = nodes.into_iter().map(|i| i >> 1).collect();
                stats.parent_hashes += 3 * nodes.len();
            }
        }
        Ok(stats)
    })
}
