//! The size-class pool of K2, on only with `ZKML_1TO1_K2`.
//!
//! Classes: 64 KiB, then 4 steps per power of two (5/8, 6/8, 7/8, 8/8 of the
//! next power), so a block wastes at most 25% [E]. Only `Work` and `Persist`
//! blocks return to the free list; free bytes past `POOL_FREE_MAX` go back to
//! the driver at once. Above 2^40 bytes a block is not pooled.

use super::{IN_USE, RawBlock, free_now, lock};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The smallest size class [E].
pub const POOL_MIN_CLASS: usize = 64 << 10;
/// Free bytes the pool may hold [E].
pub const POOL_FREE_MAX: usize = 2 << 30;
const POOL_MAX_BLOCK: usize = 1 << 40;

static FREE: Mutex<Option<HashMap<usize, Vec<usize>>>> = Mutex::new(None);
static FREE_BYTES: AtomicUsize = AtomicUsize::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);

/// The size class of a request, or `None` (not pooled).
pub(crate) fn class_size(bytes: usize) -> Option<usize> {
    if bytes == 0 || bytes > POOL_MAX_BLOCK {
        return None;
    }
    if bytes <= POOL_MIN_CLASS {
        return Some(POOL_MIN_CLASS);
    }
    let p = bytes.checked_next_power_of_two()?;
    let step = p / 8;
    let half = p / 2;
    let j = (bytes - half).div_ceil(step);
    Some(half + j * step)
}

/// A free block of class `cs`, if the pool has one.
pub(super) fn take(cs: usize) -> Option<usize> {
    let p = lock(&FREE).as_mut().and_then(|m| m.get_mut(&cs)).and_then(|v| v.pop())?;
    FREE_BYTES.fetch_sub(cs, Ordering::Relaxed);
    HITS.fetch_add(1, Ordering::Relaxed);
    Some(p)
}

/// Back to the free list, or to the driver past `POOL_FREE_MAX`.
pub(super) fn put(raw: RawBlock) {
    if FREE_BYTES.load(Ordering::Relaxed).saturating_add(raw.held) > POOL_FREE_MAX {
        free_now(raw, super::Stream::main());
        return;
    }
    IN_USE.fetch_sub(raw.held, Ordering::Relaxed);
    FREE_BYTES.fetch_add(raw.held, Ordering::Relaxed);
    lock(&FREE).get_or_insert_with(HashMap::new).entry(raw.held).or_default().push(raw.ptr);
}

/// Frees every pooled block. Returns the bytes given back.
pub(crate) fn trim() -> usize {
    let all = lock(&FREE).take().unwrap_or_default();
    let mut freed = 0;
    for (cs, ptrs) in all {
        for ptr in ptrs {
            FREE_BYTES.fetch_sub(cs, Ordering::Relaxed);
            // free_now subtracts `held` from IN_USE; these bytes left it at put.
            IN_USE.fetch_add(cs, Ordering::Relaxed);
            free_now(RawBlock { ptr, held: cs, class: super::Class::Work, pooled: true, borrowed: false }, super::Stream::main());
            freed += cs;
        }
    }
    freed
}

/// Bytes on the free list.
pub fn free_bytes() -> usize {
    FREE_BYTES.load(Ordering::Relaxed)
}

/// Allocations served from the free list.
pub fn hits() -> u64 {
    HITS.load(Ordering::Relaxed)
}
