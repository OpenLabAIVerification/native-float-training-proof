//! Tiny lock-free type-keyed registry for lazily-built `&'static` tables
//! (the per-field pow2 table, the per-(format, field) dyadic embedding
//! tables). Rust has no per-instantiation statics in generic fns, so these
//! caches need a runtime TypeId -> table map -- but the lookups sit inside
//! per-element hot loops (`to_field` over ~1.2B weights at load, pow2 in
//! every requant/cast witness), where a shared `Mutex<HashMap>` on the READ
//! path serializes all rayon workers on one cache line. Here the read path
//! is one atomic load plus a short walk of an append-only list: no locks,
//! no hashing.
//!
//! Entries are leaked (bounded: a handful of (format, field) pairs per
//! process). Two threads racing on the same missing key may both build the
//! table; both copies are identical (builders are pure functions of the
//! key), one wins the list spot first and is found by later readers, the
//! other stays reachable from its own node -- readers always see SOME valid
//! copy, so results are bit-identical either way.

use std::any::{Any, TypeId};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

pub struct Registry {
    head: AtomicPtr<Node>,
}

struct Node {
    key: (TypeId, TypeId),
    value: &'static (dyn Any + Send + Sync),
    next: *const Node,
}

impl Registry {
    pub const fn new() -> Self {
        Registry { head: AtomicPtr::new(ptr::null_mut()) }
    }

    /// Returns the table for `key`, building (and leaking) it on first use.
    /// `build` MUST be a pure function of `key`: racing builders are not
    /// deduplicated, so distinct results for the same key would make the
    /// winning copy depend on scheduling.
    pub fn get_or_build<V: Any + Send + Sync>(
        &self,
        key: (TypeId, TypeId),
        build: impl FnOnce() -> V,
    ) -> &'static V {
        let mut cur = self.head.load(Ordering::Acquire) as *const Node;
        while let Some(node) = unsafe { cur.as_ref() } {
            if node.key == key {
                return node.value.downcast_ref::<V>().expect("registry value type");
            }
            cur = node.next;
        }

        let value: &'static V = Box::leak(Box::new(build()));
        let node = Box::into_raw(Box::new(Node { key, value, next: ptr::null() }));
        loop {
            let head = self.head.load(Ordering::Acquire);
            unsafe { (*node).next = head };
            if self
                .head
                .compare_exchange(head, node, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_REG: Registry = Registry::new();

    #[test]
    fn returns_same_table_and_builds_once_per_key() {
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        let key = (TypeId::of::<u8>(), TypeId::of::<u8>());
        let a: &'static Vec<u32> = TEST_REG.get_or_build(key, || {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            vec![1, 2, 3]
        });
        let b: &'static Vec<u32> = TEST_REG.get_or_build(key, || {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            vec![1, 2, 3]
        });
        assert!(std::ptr::eq(a, b));
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);

        // A different key gets its own entry without disturbing the first.
        let key2 = (TypeId::of::<u16>(), TypeId::of::<u8>());
        let c: &'static Vec<u32> = TEST_REG.get_or_build(key2, || vec![9]);
        assert_eq!(c, &vec![9]);
        assert_eq!(a, &vec![1, 2, 3]);
    }

    #[test]
    fn concurrent_first_use_is_consistent() {
        use rayon::prelude::*;
        static REG: Registry = Registry::new();
        let key = (TypeId::of::<u32>(), TypeId::of::<u32>());
        let ptrs: Vec<usize> = (0..64)
            .into_par_iter()
            .map(|_| {
                let t: &'static Vec<u64> = REG.get_or_build(key, || (0..100).collect());
                assert_eq!(t.len(), 100);
                t as *const _ as usize
            })
            .collect();
        // All readers may not agree on WHICH copy during the race window,
        // but every copy is identical; after the race, lookups are stable.
        let final_ptr: &'static Vec<u64> = REG.get_or_build(key, || unreachable!("already built"));
        assert_eq!(final_ptr.len(), 100);
        assert!(!ptrs.is_empty());
    }
}
