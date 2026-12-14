//! K2: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! Part 1: the device byte layout of every `DevElem`. The
//! model writes the bytes from the decimal value of each element, so it shares
//! no conversion code with `core.rs` or `backend.rs`.

use crate::gpu1to1::core::{B, Digest, E, S};

/// The Goldilocks prime.
pub const P: u64 = 0xffff_ffff_0000_0001;

/// Canonical limb of a base element, from its decimal form.
pub fn limb(x: B) -> u64 {
    let s = format!("{x}");
    if s.is_empty() { 0 } else { s.parse::<u64>().unwrap_or(u64::MAX) }
}

/// The device bytes of a slice, as the model sees them.
pub trait ModelLayout: Sized {
    fn model_bytes(src: &[Self]) -> Vec<u8>;
}

impl ModelLayout for B {
    fn model_bytes(src: &[Self]) -> Vec<u8> {
        src.iter().flat_map(|x| limb(*x).to_le_bytes()).collect()
    }
}

impl ModelLayout for E {
    fn model_bytes(src: &[Self]) -> Vec<u8> {
        src.iter().flat_map(|x| crate::goldilocks::ext_coords(x).into_iter().flat_map(|c| limb(c).to_le_bytes())).collect()
    }
}

impl ModelLayout for S {
    fn model_bytes(src: &[Self]) -> Vec<u8> {
        src.iter().flat_map(|x| x.iter().flat_map(|c| c.to_le_bytes())).collect()
    }
}

macro_rules! model_int {
    ($t:ty) => {
        impl ModelLayout for $t {
            fn model_bytes(src: &[Self]) -> Vec<u8> {
                src.iter().flat_map(|x| x.to_le_bytes()).collect()
            }
        }
    };
}
model_int!(u64);
model_int!(u32);
model_int!(i64);
model_int!(u8);

impl ModelLayout for Digest {
    fn model_bytes(src: &[Self]) -> Vec<u8> {
        src.iter().flat_map(|x| x.iter().copied()).collect()
    }
}

/// A small deterministic generator for test values (splitmix64).
pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Edge limbs first (0, 1, p-1, p-2), then uniform canonical limbs.
    pub fn limb(&mut self, i: usize) -> u64 {
        match i % 64 {
            0 => 0,
            1 => 1,
            2 => P - 1,
            3 => P - 2,
            _ => self.next() % P,
        }
    }
}

/// Test values of every `DevElem` type, at length `n`.
pub fn sample_b(n: usize, seed: u64) -> Vec<B> {
    let mut m = Mix(seed);
    (0..n).map(|i| B::from(m.limb(i))).collect()
}
pub fn sample_e(n: usize, seed: u64) -> Vec<E> {
    let mut m = Mix(seed);
    // Coordinate j draws limb(i + 7 j), in coordinate order.
    (0..n)
        .map(|i| crate::goldilocks::ext_from_coords(std::array::from_fn(|j| B::from(m.limb(i + 7 * j)))))
        .collect()
}
pub fn sample_s(n: usize, seed: u64) -> Vec<S> {
    let mut m = Mix(seed);
    (0..n).map(|i| std::array::from_fn(|j| m.limb(i + 5 * j))).collect()
}
pub fn sample_u64(n: usize, seed: u64) -> Vec<u64> {
    let mut m = Mix(seed);
    (0..n).map(|i| if i == 1 { u64::MAX } else { m.next() }).collect()
}
pub fn sample_u32(n: usize, seed: u64) -> Vec<u32> {
    sample_u64(n, seed).into_iter().map(|x| x as u32).collect()
}
pub fn sample_i64(n: usize, seed: u64) -> Vec<i64> {
    let mut m = Mix(seed);
    (0..n).map(|i| if i == 1 { i64::MIN } else { m.next() as i64 }).collect()
}
pub fn sample_u8(n: usize, seed: u64) -> Vec<u8> {
    sample_u64(n, seed).into_iter().map(|x| x as u8).collect()
}
pub fn sample_digest(n: usize, seed: u64) -> Vec<Digest> {
    let mut m = Mix(seed);
    (0..n)
        .map(|_| {
            let mut d = [0u8; 32];
            for c in d.chunks_exact_mut(8) {
                c.copy_from_slice(&m.next().to_le_bytes());
            }
            d
        })
        .collect()
}

/// Lengths of the layout cases: both sides of the parallel pack floor (2^14).
pub const LAYOUT_LENS: &[usize] = &[0, 1, 7, 4095, 4096, (1 << 14) - 1, 1 << 14, (1 << 14) + 3];

/// Part 2: the size-class map and the free list, as a model.
pub const MODEL_MIN_CLASS: usize = 64 << 10;
pub const MODEL_MAX_BLOCK: usize = 1 << 40;

/// The class of a request: the smallest of {64 KiB} and {5/8, 6/8, 7/8, 1} x
/// a power of two that holds it; `None` above 2^40 bytes or for 0.
pub fn class_size_model(bytes: usize) -> Option<usize> {
    if bytes == 0 || bytes > MODEL_MAX_BLOCK {
        return None;
    }
    let mut p = MODEL_MIN_CLASS;
    if bytes <= p {
        return Some(p);
    }
    while p < bytes {
        p *= 2;
    }
    (5..=8).map(|k| p / 8 * k).find(|&c| c >= bytes)
}

/// The free list of the pool: alloc takes a block of the class if one is
/// free, drop returns it unless the free bytes would pass `free_max`.
#[derive(Default)]
pub struct PoolModel {
    pub free: std::collections::BTreeMap<usize, usize>,
    pub free_bytes: usize,
    pub hits: u64,
    pub driver_allocs: u64,
    pub driver_frees: u64,
    pub free_max: usize,
}

impl PoolModel {
    pub fn new(free_max: usize) -> Self {
        PoolModel { free_max, ..Default::default() }
    }
    /// Returns the class handed out.
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let c = class_size_model(bytes).unwrap_or(bytes);
        match self.free.get_mut(&c) {
            Some(n) if *n > 0 => {
                *n -= 1;
                self.free_bytes -= c;
                self.hits += 1;
            }
            _ => self.driver_allocs += 1,
        }
        c
    }
    pub fn drop_block(&mut self, class: usize) {
        if self.free_bytes + class > self.free_max {
            self.driver_frees += 1;
        } else {
            *self.free.entry(class).or_default() += 1;
            self.free_bytes += class;
        }
    }
    pub fn trim(&mut self) -> usize {
        let b = self.free_bytes;
        self.driver_frees += self.free.values().map(|&n| n as u64).sum::<u64>();
        self.free.clear();
        self.free_bytes = 0;
        b
    }
}

/// Part 3: the pressure path, as a model. Order: (a) trim
/// the free list, (b) unheld mirror views LRU, then trim again, (c) check
/// again, (d) `OverCap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorM {
    pub name: &'static str,
    pub bytes: usize,
    pub tick: u64,
    pub held: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassM {
    Pooled,
    Unpooled,
}

pub struct PressureModel {
    pub cap: usize,
    pub in_use: usize,
    pub pool: PoolModel,
    pub mirrors: Vec<MirrorM>,
    pub tick: u64,
    /// Every eviction, in order.
    pub log: Vec<&'static str>,
}

impl PressureModel {
    pub fn new(cap: usize, free_max: usize) -> Self {
        PressureModel {
            cap,
            in_use: 0,
            pool: PoolModel::new(free_max),
            mirrors: Vec::new(),
            tick: 0,
            log: Vec::new(),
        }
    }

    /// Returns the bytes held, or `None` for `OverCap`.
    pub fn alloc(&mut self, bytes: usize, class: ClassM) -> Option<usize> {
        let cs = if class == ClassM::Pooled { class_size_model(bytes) } else { None };
        if let Some(c) = cs {
            if self.pool.free.get(&c).copied().unwrap_or(0) > 0 {
                self.pool.alloc(bytes);
                self.in_use += c;
                return Some(c);
            }
        }
        let held = cs.unwrap_or(bytes);
        let need = |s: &Self| s.in_use + s.pool.free_bytes + held;
        if need(self) > self.cap {
            let n = need(self) - self.cap;
            self.pressure(n);
            if need(self) > self.cap {
                return None;
            }
        }
        if cs.is_some() {
            self.pool.driver_allocs += 1;
        }
        self.in_use += held;
        Some(held)
    }

    /// A block of `held` bytes goes back (pooled or to the driver).
    pub fn free(&mut self, held: usize, class: ClassM) {
        self.in_use -= held;
        if class == ClassM::Pooled {
            self.pool.drop_block(held);
        }
    }

    fn pressure(&mut self, need: usize) -> usize {
        let start = self.in_use + self.pool.free_bytes;
        let freed = |s: &Self| start - (s.in_use + s.pool.free_bytes);
        self.pool.trim();
        if freed(self) < need {
            let n = need - freed(self);
            self.evict_lru(n);
            self.pool.trim();
        }
        freed(self)
    }

    fn evict_lru(&mut self, need: usize) -> usize {
        let mut cand: Vec<(u64, usize)> =
            self.mirrors.iter().enumerate().filter(|(_, m)| !m.held).map(|(i, m)| (m.tick, i)).collect();
        cand.sort_unstable();
        let mut freed = 0;
        let mut gone = Vec::new();
        for (_, i) in cand {
            if freed >= need {
                break;
            }
            freed += self.mirrors[i].bytes;
            gone.push(i);
        }
        gone.sort_unstable_by(|a, b| b.cmp(a));
        let mut names = Vec::new();
        for i in gone {
            let m = self.mirrors.remove(i);
            let c = class_size_model(m.bytes).unwrap_or(m.bytes);
            self.free(c, ClassM::Pooled);
            names.push((m.tick, m.name));
        }
        names.sort_unstable();
        self.log.extend(names.into_iter().map(|(_, n)| n));
        freed
    }

    pub fn publish(&mut self, name: &'static str, bytes: usize) -> Option<usize> {
        let h = self.alloc(bytes, ClassM::Pooled)?;
        self.tick += 1;
        self.mirrors.push(MirrorM { name, bytes, tick: self.tick, held: false });
        Some(h)
    }

    /// A lookup: bumps the tick; `hold` keeps the view.
    pub fn lookup(&mut self, name: &str, hold: bool) -> bool {
        self.tick += 1;
        let t = self.tick;
        match self.mirrors.iter_mut().find(|m| m.name == name) {
            Some(m) => {
                m.tick = t;
                m.held |= hold;
                true
            }
            None => false,
        }
    }

    pub fn present(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.mirrors.iter().map(|m| m.name).collect();
        v.sort_unstable();
        v
    }
}

/// The planted over-cap sequence, at a cap of `base + 64 MiB`.
/// Each step: (label, expected alloc result). The device case runs the same.
pub fn planted_sequence(m: &mut PressureModel) -> Vec<(&'static str, bool, Vec<&'static str>)> {
    let mib = 1usize << 20;
    let mut out = Vec::new();
    let mut rec = |m: &PressureModel, label: &'static str, ok: bool| out.push((label, ok, m.present()));
    let ok = m.publish("A", 8 * mib).is_some() && m.publish("B", 8 * mib).is_some();
    let ok = ok && m.publish("C", 8 * mib).is_some();
    rec(m, "publish A B C", ok);
    m.lookup("B", true);
    m.lookup("A", false);
    for (label, bytes) in [("X1 16 MiB", 16 * mib), ("X2 16 MiB", 16 * mib), ("X3 16 MiB", 16 * mib), ("X4 8 MiB", 8 * mib)] {
        let ok = m.alloc(bytes, ClassM::Pooled).is_some();
        rec(m, label, ok);
    }
    let ok = m.alloc(mib, ClassM::Pooled).is_some();
    rec(m, "X5 1 MiB", ok);
    m.free(16 * mib, ClassM::Pooled);
    let ok = m.alloc(12 * mib, ClassM::Pooled).is_some();
    rec(m, "drop X1, X6 12 MiB", ok);
    let ok = m.alloc(4 * mib, ClassM::Pooled).is_some();
    rec(m, "X7 4 MiB", ok);
    out
}

/// Brief 10.4: the chunks of a slot transfer of `n` u64 through slots of
/// `slot` u64, in order, as `(offset, len)`. Empty for `n == 0` or `slot == 0`.
pub fn xfer_chunks(n: usize, slot: usize) -> Vec<(usize, usize)> {
    if slot == 0 {
        return Vec::new();
    }
    (0..n.div_ceil(slot)).map(|i| (i * slot, slot.min(n - i * slot))).collect()
}

/// The slot each chunk uses: 2 slots, alternating (double buffer).
pub fn xfer_slot_of(chunk: usize) -> usize {
    chunk % 2
}

/// Part 5: the extent map of the host Secret store pool (R-12 (b0)). Pure
/// address arithmetic, shared by `k2/host_store.rs`: the store pins chunks
/// (`(base, len)`) and keeps them to teardown; entries are carved best fit at
/// `ARENA_ALIGN`, and a give coalesces with its free neighbours. Every size is
/// a function of the request sizes, which come from public shapes (R-SC).
pub const ARENA_ALIGN: usize = 4096;
/// The first chunk; later ones grow with the pool (half of it), to the max.
/// An entry past the max gets a chunk of its own entry size, so a chunk
/// tail (pinned and resident, never handed out) stays under the max.
pub const ARENA_CHUNK_MIN: usize = 64 << 20;
pub const ARENA_CHUNK_MAX: usize = 1 << 30;
/// Growth chunk sizes are multiples of this (one transparent huge page).
pub const ARENA_CHUNK_GRAIN: usize = 2 << 20;

struct ArenaChunk {
    base: usize,
    len: usize,
    /// Bytes below this offset were handed out at least once.
    hw: usize,
    live: usize,
    tag: u8,
    /// Free extents: offset to length, disjoint and coalesced.
    free: std::collections::BTreeMap<usize, usize>,
}

/// A chunk given back by `Arena::drain_idle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleChunk {
    pub base: usize,
    pub len: usize,
    /// Bytes from `base` that were ever handed out (the scrub range).
    pub hw: usize,
    pub tag: u8,
}

pub struct Arena {
    chunks: Vec<ArenaChunk>,
}

fn round_up(x: usize, m: usize) -> Option<usize> {
    x.checked_add(m - 1).map(|y| y / m * m)
}

impl Arena {
    pub const fn new() -> Arena {
        Arena { chunks: Vec::new() }
    }

    /// The bytes an entry of `bytes` occupies.
    pub fn entry_bytes(bytes: usize) -> Option<usize> {
        round_up(bytes, ARENA_ALIGN)
    }

    /// Pinned bytes: the sum of the chunks.
    pub fn pinned(&self) -> usize {
        self.chunks.iter().map(|c| c.len).sum()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Best fit over every chunk (smallest extent, then lowest chunk and
    /// offset): the address of a new entry of `bytes`, or `None`.
    pub fn take(&mut self, bytes: usize) -> Option<usize> {
        let need = Self::entry_bytes(bytes).filter(|&n| n > 0)?;
        let mut best: Option<(usize, usize, usize)> = None;
        for (ci, c) in self.chunks.iter().enumerate() {
            for (&off, &len) in &c.free {
                if len >= need && best.is_none_or(|(_, _, bl)| len < bl) {
                    best = Some((ci, off, len));
                }
            }
        }
        let (ci, off, len) = best?;
        let c = &mut self.chunks[ci];
        c.free.remove(&off);
        if len > need {
            c.free.insert(off + need, len - need);
        }
        c.live += need;
        c.hw = c.hw.max(off + need);
        Some(c.base + off)
    }

    /// Gives back the entry at `addr` taken for `bytes`. False (and no change)
    /// if `addr` is in no chunk or the range overlaps a free extent.
    pub fn give(&mut self, addr: usize, bytes: usize) -> bool {
        let Some(need) = Self::entry_bytes(bytes).filter(|&n| n > 0) else { return false };
        let Some(c) = self.chunks.iter_mut().find(|c| addr >= c.base && addr - c.base < c.len) else {
            return false;
        };
        let off = addr - c.base;
        if off % ARENA_ALIGN != 0 || off + need > c.len || c.live < need {
            return false;
        }
        let prev = c.free.range(..off).next_back().map(|(&o, &l)| (o, l));
        let next = c.free.range(off..).next().map(|(&o, &l)| (o, l));
        if prev.is_some_and(|(o, l)| o + l > off) || next.is_some_and(|(o, _)| o < off + need) {
            return false;
        }
        let (mut start, mut len) = (off, need);
        if let Some((o, l)) = prev.filter(|&(o, l)| o + l == off) {
            c.free.remove(&o);
            start = o;
            len += l;
        }
        if let Some((o, l)) = next.filter(|&(o, _)| o == off + need) {
            c.free.remove(&o);
            len += l;
        }
        c.free.insert(start, len);
        c.live -= need;
        true
    }

    /// A new chunk of `len` bytes at `base` (page aligned), all free.
    pub fn add_chunk(&mut self, base: usize, len: usize, tag: u8) {
        let mut free = std::collections::BTreeMap::new();
        free.insert(0, len);
        self.chunks.push(ArenaChunk { base, len, hw: 0, live: 0, tag, free });
    }

    /// Removes the chunks that hold no live entry and returns them.
    pub fn drain_idle(&mut self) -> Vec<IdleChunk> {
        let mut out = Vec::new();
        self.chunks.retain(|c| {
            let idle = c.live == 0;
            if idle {
                out.push(IdleChunk { base: c.base, len: c.len, hw: c.hw, tag: c.tag });
            }
            !idle
        });
        out
    }

    /// The length of the next chunk for a request of `bytes`, or `None` if
    /// it does not fit in `room` (the cap minus the pinned bytes).
    pub fn next_chunk(&self, bytes: usize, room: Option<usize>) -> Option<usize> {
        let min = Self::entry_bytes(bytes).filter(|&n| n > 0)?;
        let want = if min > ARENA_CHUNK_MAX {
            min
        } else {
            let grow = (self.pinned() / 2).clamp(ARENA_CHUNK_MIN, ARENA_CHUNK_MAX);
            round_up(min.max(grow), ARENA_CHUNK_GRAIN)?
        };
        match room {
            None => Some(want),
            Some(r) if r < min => None,
            Some(r) => Some(want.min(r / ARENA_ALIGN * ARENA_ALIGN).max(min)),
        }
    }

    /// Free extents `(addr, len)` cut to each chunk's handed-out prefix.
    pub fn free_touched(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for c in &self.chunks {
            for (&o, &l) in c.free.range(..c.hw) {
                out.push((c.base + o, l.min(c.hw - o)));
            }
        }
        out
    }
}

impl Default for Arena {
    fn default() -> Arena {
        Arena::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu1to1::core::DevElem;

    #[test]
    fn pressure_model_planted_sequence() {
        let mib = 1usize << 20;
        let mut m = PressureModel::new(64 * mib, 2 << 30);
        let steps = planted_sequence(&mut m);
        let want: Vec<(&str, bool, Vec<&str>)> = vec![
            ("publish A B C", true, vec!["A", "B", "C"]),
            ("X1 16 MiB", true, vec!["A", "B", "C"]),
            ("X2 16 MiB", true, vec!["A", "B", "C"]),
            ("X3 16 MiB", true, vec!["A", "B"]),
            ("X4 8 MiB", true, vec!["B"]),
            ("X5 1 MiB", false, vec!["B"]),
            ("drop X1, X6 12 MiB", true, vec!["B"]),
            ("X7 4 MiB", true, vec!["B"]),
        ];
        let got: Vec<(&str, bool, Vec<&str>)> = steps.iter().map(|(l, o, p)| (*l, *o, p.clone())).collect();
        assert_eq!(got, want);
        assert_eq!(m.log, vec!["C", "A"], "eviction order");
        assert_eq!(m.in_use, 64 * mib);
        assert_eq!(m.pool.free_bytes, 0, "the pressure path trimmed the dropped X1");
    }

    #[test]
    fn pressure_model_counts_an_evicted_view_once() {
        let mib = 1usize << 20;
        let mut m = PressureModel::new(64 * mib, 2 << 30);
        assert!(m.alloc(16 * mib, ClassM::Pooled).is_some());
        assert!(m.publish("M", 16 * mib).is_some());
        assert!(m.publish("N", 16 * mib).is_some());
        assert!(m.alloc(16 * mib, ClassM::Unpooled).is_some());
        assert_eq!(m.alloc(32 * mib, ClassM::Pooled), Some(32 * mib));
        assert_eq!(m.log, vec!["M", "N"]);
        assert_eq!(m.in_use, 64 * mib);
    }

    #[test]
    fn pressure_model_held_view_never_goes() {
        let mib = 1usize << 20;
        let mut m = PressureModel::new(16 * mib, 2 << 30);
        assert!(m.publish("H", 8 * mib).is_some());
        m.lookup("H", true);
        assert!(m.alloc(8 * mib, ClassM::Unpooled).is_some());
        assert_eq!(m.alloc(mib, ClassM::Pooled), None);
        assert!(m.log.is_empty());
        m.free(8 * mib, ClassM::Unpooled);
        assert_eq!(m.alloc(mib, ClassM::Pooled), Some(mib));
    }

    fn check<T: DevElem + ModelLayout + PartialEq + std::fmt::Debug>(name: &str, gen_fn: fn(usize, u64) -> Vec<T>) {
        for &n in LAYOUT_LENS {
            let v = gen_fn(n, 0x5eed ^ n as u64);
            let mut bytes = vec![0u8; n * T::BYTES];
            T::pack(&v, &mut bytes);
            assert_eq!(bytes, T::model_bytes(&v), "{name} n={n}: pack != model");
            assert_eq!(T::unpack(&bytes), v, "{name} n={n}: unpack(pack) != id");
        }
    }

    #[test]
    fn layout_of_every_dev_elem_equals_the_model() {
        check::<B>("B", sample_b);
        check::<E>("E", sample_e);
        check::<S>("S", sample_s);
        check::<u64>("u64", sample_u64);
        check::<u32>("u32", sample_u32);
        check::<i64>("i64", sample_i64);
        check::<u8>("u8", sample_u8);
        check::<Digest>("Digest", sample_digest);
    }

    #[test]
    fn model_limb_agrees_with_the_pin_conversions() {
        for &n in LAYOUT_LENS {
            let b = sample_b(n, 11 + n as u64);
            let pin: Vec<u64> = crate::backend::conv_to_u64(&b);
            let model: Vec<u64> = b.iter().map(|x| limb(*x)).collect();
            assert_eq!(pin, model, "B n={n}: conv_to_u64 != model");
            let e = sample_e(n, 13 + n as u64);
            let pin_e = crate::backend::flat_ext_par(&e);
            let model_e: Vec<u64> = e.iter().flat_map(|x| crate::goldilocks::ext_coords(x).map(limb)).collect();
            assert_eq!(pin_e, model_e, "E n={n}: flat_ext_par != model");
            assert_eq!(crate::backend::conv_from_u64(model.clone()), b, "B n={n}: conv_from_u64");
            assert_eq!(crate::backend::conv_ext_from_u64(&model_e), e, "E n={n}: conv_ext_from_u64");
        }
    }

    #[test]
    fn size_classes_hold_the_request_and_waste_at_most_a_quarter() {
        let mut m = Mix(99);
        let mut sizes: Vec<usize> = vec![1, 2, 4095, 65535, 65536, 65537, 98304, 98305, 1 << 20, (1 << 20) + 1];
        sizes.extend((0..2000).map(|_| (m.next() % (1u64 << 36)) as usize + 1));
        let mut last = 0;
        sizes.sort_unstable();
        for b in sizes {
            let c = class_size_model(b).unwrap_or(0);
            assert!(c >= b, "class {c} < {b}");
            assert!(c >= MODEL_MIN_CLASS, "under the floor");
            assert!(b <= MODEL_MIN_CLASS || 4 * c <= 5 * b + 4 * 8, "waste past 25%: {b} -> {c}");
            assert_eq!(class_size_model(c), Some(c), "class of a class");
            assert!(c >= last, "not monotone at {b}");
            last = c;
        }
        assert_eq!(class_size_model(0), None);
        assert_eq!(class_size_model(MODEL_MAX_BLOCK + 1), None);
        assert_eq!(class_size_model(65537), Some(81920));
        assert_eq!(class_size_model(100_000), Some(114688));
    }

    #[test]
    fn pool_model_reuses_and_respects_the_free_cap() {
        let mut p = PoolModel::new(3 * MODEL_MIN_CLASS);
        let a = p.alloc(10);
        let b = p.alloc(MODEL_MIN_CLASS);
        assert_eq!((a, b, p.driver_allocs, p.hits), (MODEL_MIN_CLASS, MODEL_MIN_CLASS, 2, 0));
        p.drop_block(a);
        p.drop_block(b);
        assert_eq!(p.free_bytes, 2 * MODEL_MIN_CLASS);
        assert_eq!(p.alloc(1), MODEL_MIN_CLASS);
        assert_eq!(p.hits, 1);
        let big = p.alloc(3 * MODEL_MIN_CLASS);
        p.drop_block(big);
        assert_eq!(p.driver_frees, 1, "a drop past the free cap goes to the driver");
        assert_eq!(p.trim(), MODEL_MIN_CLASS);
        assert_eq!(p.free_bytes, 0);
    }

    #[test]
    fn xfer_chunks_cover_every_u64_once_in_order() {
        for slot in [1usize, 2, 8, 1 << 21] {
            for n in [0usize, 1, 7, 8, 9, 4095, 1 << 21, (1 << 21) + 1, (1 << 22) - 1, (1 << 24) + 5] {
                let c = xfer_chunks(n, slot);
                assert_eq!(c.len(), n.div_ceil(slot), "n={n} slot={slot}");
                let mut at = 0;
                for (i, &(off, len)) in c.iter().enumerate() {
                    assert_eq!(off, at, "n={n} slot={slot} chunk {i}");
                    assert!(len >= 1 && len <= slot, "n={n} slot={slot} chunk {i} len {len}");
                    assert!(i + 1 == c.len() || len == slot, "only the last chunk is short");
                    at += len;
                }
                assert_eq!(at, n, "n={n} slot={slot}");
            }
        }
        assert!(xfer_chunks(5, 0).is_empty());
        // an even slot keeps the ext (c0, c1) pairs inside one chunk
        assert!(xfer_chunks(2 * ((1 << 22) + 3), 1 << 21).iter().all(|&(o, l)| o % 2 == 0 && l % 2 == 0));
        assert_eq!((0..5).map(xfer_slot_of).collect::<Vec<_>>(), vec![0, 1, 0, 1, 0]);
    }

    #[test]
    fn arena_best_fit_coalesces_and_reuses_the_same_address() {
        let mut a = Arena::new();
        assert_eq!(a.take(1), None, "no chunk: a miss");
        let base = 1usize << 40;
        a.add_chunk(base, 64 << 20, 1);
        let e = a.take(80_000).unwrap();
        assert_eq!(e, base);
        assert!(a.give(e, 80_000));
        assert!(!a.give(e, 80_000), "a double give is refused");
        assert_eq!(a.take(80_000), Some(base), "the scrubbed block is reused");
        assert!(a.give(base, 80_000));
        // 3 entries, middle given back, then both sides: 1 extent again.
        let x = a.take(4096).unwrap();
        let y = a.take(8192).unwrap();
        let z = a.take(4096).unwrap();
        assert_eq!((x, y, z), (base, base + 4096, base + 12288));
        assert!(a.give(y, 8192));
        assert_eq!(a.take(5000), Some(y), "best fit takes the 8 KiB hole");
        assert!(a.give(y, 5000) && a.give(x, 4096) && a.give(z, 4096));
        assert_eq!(a.free_touched(), vec![(base, 81_920)], "1 extent, cut to the high-water mark");
        assert_eq!(a.drain_idle(), vec![IdleChunk { base, len: 64 << 20, hw: 81_920, tag: 1 }]);
        assert_eq!(a.pinned(), 0);
        assert!(!a.give(base, 4096), "an address in no chunk is refused");
    }

    #[test]
    fn arena_best_fit_prefers_the_smallest_extent_over_chunks() {
        let mut a = Arena::new();
        a.add_chunk(1 << 30, 1 << 20, 0);
        a.add_chunk(1 << 31, 1 << 16, 0);
        assert_eq!(a.take(4096), Some(1 << 31), "the smaller chunk fits best");
        assert_eq!(a.take(1 << 20), Some(1 << 30));
        assert_eq!(a.take(1 << 16), None, "60 KiB left in chunk 2");
        assert!(a.give(1 << 30, 1 << 20));
        assert_eq!(a.drain_idle().len(), 1, "only the chunk with no live entry drains");
        assert_eq!(a.chunk_count(), 1);
    }

    #[test]
    fn arena_chunk_sizes_grow_and_respect_the_room() {
        let mut a = Arena::new();
        assert_eq!(a.next_chunk(0, None), None);
        assert_eq!(a.next_chunk(1, None), Some(ARENA_CHUNK_MIN));
        assert_eq!(a.next_chunk(ARENA_CHUNK_MIN + 1, None), Some(ARENA_CHUNK_MIN + ARENA_CHUNK_GRAIN));
        assert_eq!(a.next_chunk(80_000, Some(79_999)), None, "the cap refuses");
        assert_eq!(a.next_chunk(80_000, Some(100_000)), Some(98_304), "a small room caps the chunk");
        let mut pinned = 0usize;
        let mut n = 0;
        while pinned < 86_522_753_088 {
            let c = a.next_chunk(1 << 20, None).unwrap();
            assert!(c % ARENA_CHUNK_GRAIN == 0 && c <= ARENA_CHUNK_MAX);
            a.add_chunk((n + 1) << 36, c, 0);
            pinned += c;
            n += 1;
        }
        assert!(n <= 96, "{n} chunks for the 86.5 GB peak of the 1x4096x1 store");
        assert_eq!(a.next_chunk(1, None), Some(ARENA_CHUNK_MAX), "growth stops at the max");
        assert_eq!(a.next_chunk(ARENA_CHUNK_MAX, None), Some(ARENA_CHUNK_MAX));
        assert_eq!(a.next_chunk(5 << 30, None), Some(5 << 30), "a large entry gets its own size");
        let odd = ARENA_CHUNK_MAX + 1;
        assert_eq!(a.next_chunk(odd, None), Some(ARENA_CHUNK_MAX + ARENA_ALIGN), "no grain rounding past the max");
        assert_eq!(a.next_chunk(odd, Some(odd)), None, "the cap refuses an exact chunk too");
        assert_eq!(a.next_chunk(odd, Some(odd + ARENA_ALIGN)), Some(ARENA_CHUNK_MAX + ARENA_ALIGN));
    }

    /// Every chunk is either at most `ARENA_CHUNK_MAX` or exactly 1 entry, so
    /// a fresh chunk adds at most `ARENA_CHUNK_MAX` bytes past its entry.
    #[test]
    fn arena_chunk_tail_is_under_the_max() {
        let mut a = Arena::new();
        let mut m = Mix(0x7a11);
        let mut live: Vec<(usize, usize)> = Vec::new();
        let mut n = 0usize;
        for i in 0..4000 {
            if !live.is_empty() && m.next() % 3 == 0 {
                let (p, b) = live.swap_remove(m.next() as usize % live.len());
                assert!(a.give(p, b));
            }
            let bytes = match m.next() % 8 {
                0 => (1 << 30) + (m.next() as usize % (4 << 30)),
                1 => (512 << 20) + (m.next() as usize % (512 << 20)),
                _ => 1 + m.next() as usize % (64 << 20),
            };
            let p = match a.take(bytes) {
                Some(p) => p,
                None => {
                    let c = a.next_chunk(bytes, None).unwrap();
                    let need = Arena::entry_bytes(bytes).unwrap();
                    if need > ARENA_CHUNK_MAX {
                        assert_eq!(c, need, "step {i}: an exact chunk");
                    } else {
                        assert!(c <= ARENA_CHUNK_MAX && c >= need, "step {i}: chunk {c} for {need}");
                    }
                    n += 1;
                    a.add_chunk(n << 40, c, 0);
                    a.take(bytes).unwrap()
                }
            };
            live.push((p, bytes));
        }
        assert!(n > 10, "{n} chunks: the walk did not grow the pool");
    }

    #[test]
    fn edge_limbs_are_canonical() {
        let b = sample_b(4, 1);
        assert_eq!(b.iter().map(|x| limb(*x)).collect::<Vec<_>>(), vec![0, 1, P - 1, P - 2]);
        assert_eq!(limb(B::from(P)), 0, "p reduces to 0");
    }
}
