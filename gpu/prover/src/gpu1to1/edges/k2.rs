//! K2 edge set: device arena, mirror registry, `SecretBuf`. Cases are scenario
//! specs with a host model of the expected outcome (cap rule, LRU order, reuse
//! counts, fingerprint sampling). No device type is named: the device test maps
//! `ElemTy`, `ClassTy` and `Step` to its own. The `res.materialize` /
//! `res.adopt` twins have no edges yet.
#![allow(dead_code)]
use super::*;

/// The `DevElem` impls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemTy {
    B,
    E,
    S,
    U64,
    U32,
    I64,
    U8,
    Digest,
}
pub const ELEMS: [ElemTy; 8] =
    [ElemTy::B, ElemTy::E, ElemTy::S, ElemTy::U64, ElemTy::U32, ElemTy::I64, ElemTy::U8, ElemTy::Digest];
impl ElemTy {
    /// `DevElem::BYTES`.
    pub fn bytes(self) -> usize {
        match self {
            ElemTy::B | ElemTy::U64 | ElemTy::I64 => 8,
            ElemTy::E | ElemTy::S => 16,
            ElemTy::U32 => 4,
            ElemTy::U8 => 1,
            ElemTy::Digest => 32,
        }
    }
    /// `len` elements as host bytes in the device layout (little-endian limbs), per fill.
    /// Field types hold canonical limbs; integers hold the raw pattern.
    pub fn host_bytes(self, len: usize, fill: Fill, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * self.bytes());
        let limbs = |n: usize| fill_raw_b(fill, n, seed);
        match self {
            ElemTy::B | ElemTy::U64 | ElemTy::I64 => limbs(len).iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            ElemTy::E | ElemTy::S => fill_raw_e(fill, len, seed).iter().for_each(|x| {
                out.extend_from_slice(&x[0].to_le_bytes());
                out.extend_from_slice(&x[1].to_le_bytes());
            }),
            ElemTy::U32 => limbs(len).iter().for_each(|x| out.extend_from_slice(&((*x >> 7) as u32).to_le_bytes())),
            ElemTy::U8 => limbs(len).iter().for_each(|x| out.push((*x >> 11) as u8)),
            ElemTy::Digest => limbs(len * 4).iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        }
        out
    }
}

/// `k2::Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassTy {
    Work,
    Persist,
    Secret,
}
pub const CLASSES: [ClassTy; 3] = [ClassTy::Work, ClassTy::Persist, ClassTy::Secret];

/// A forced error at an FFI step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Malloc,
    Memset,
    H2d,
    D2h,
    Free,
    StreamSync,
    CopyStreamWait,
    HostAlloc,
    EventRecord,
}
pub const STEPS: [Step; 9] = [
    Step::Malloc,
    Step::Memset,
    Step::H2d,
    Step::D2h,
    Step::Free,
    Step::StreamSync,
    Step::CopyStreamWait,
    Step::HostAlloc,
    Step::EventRecord,
];

/// `alloc` + `upload` + `download` of `len` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundTrip {
    pub elem: ElemTy,
    pub len: usize,
    pub class: ClassTy,
    pub fill: Fill,
    pub seed: u64,
}
impl RoundTrip {
    pub fn host(&self) -> Vec<u8> {
        self.elem.host_bytes(self.len, self.fill, self.seed)
    }
}

/// What a live block is, for the pressure path: freed in the order free list,
/// then mirror views (LRU, not held by a twin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// A `Work`, `Persist` or `Secret` block in use, or a view a twin holds: nothing frees it.
    InUse,
    /// A published mirror view that no twin holds.
    Mirror,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    Ok,
    OverCap,
}
/// An allocation of `req` bytes with `cap` bytes of arena and `held` blocks live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapSpec {
    pub cap: usize,
    pub held: Vec<(usize, Held)>,
    pub req: usize,
    pub class: ClassTy,
}
impl CapSpec {
    pub fn in_use(&self) -> usize {
        self.held.iter().map(|h| h.0).sum()
    }
    /// The model: reclaim mirrors, then retry.
    pub fn expect(&self) -> Expect {
        let freeable: usize = self.held.iter().filter(|h| h.1 == Held::Mirror).map(|h| h.0).sum();
        if self.in_use() - freeable + self.req <= self.cap { Expect::Ok } else { Expect::OverCap }
    }
}

/// A `Block` or `DevView` dropped on a worker thread (a rayon closure): freed by the owner thread
/// at its next K2 call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropSpec {
    pub elem: ElemTy,
    pub len: usize,
    pub view: bool,
    pub threads: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultSpec {
    pub step: Step,
    pub elem: ElemTy,
    pub len: usize,
    pub class: ClassTy,
}

/// Mirror address reuse: publish a host vector, then offer a vector at the same
/// address and length with one limb changed. `fp_equal` says whether the 64-sample fingerprint
/// (`src/sumcheck_ext.rs:937`) still matches: the gate-mode byte compare must refuse the reuse in
/// both cases (`DevErr::Shape("stale mirror")`); with an equal fingerprint only that compare saves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReuseSpec {
    pub elem: ElemTy, // B, U64 or I64: the byte fingerprint
    pub len: usize,
    pub flip_at: Option<usize>,
    pub fp_equal: bool,
    pub seed: u64,
}

/// Which indices the fingerprint of a `len`-element vector reads (the stride rule of
/// `resident_fingerprint`): every `max(len/64, 1)`-th index from 0, plus the first and last.
pub fn fp_reads(len: usize, i: usize) -> bool {
    if len == 0 || i >= len {
        return false;
    }
    let stride = (len / 64).max(1);
    i % stride == 0 || i == 0 || i == len - 1
}
/// The first index the fingerprint does not read, if any.
pub fn first_unread(len: usize) -> Option<usize> {
    (0..len).find(|&i| !fp_reads(len, i))
}
/// An index the fingerprint reads and that is not 0 or `len - 1`, if any.
pub fn an_interior_read(len: usize) -> Option<usize> {
    (1..len.saturating_sub(1)).find(|&i| fp_reads(len, i))
}

/// A byte-budget LRU of published views. `sizes[i]` is view `i`'s bytes; `ops` is the access
/// sequence after all are published in order (`Touch(i)`); then `need` bytes are requested
/// under `cap`. `evicted()` is the model's eviction order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LruSpec {
    pub sizes: Vec<usize>,
    pub touches: Vec<usize>,
    /// Views a twin holds while the pressure arrives (never evicted).
    pub held: Vec<usize>,
    pub cap: usize,
    pub need: usize,
}
impl LruSpec {
    /// Evict least recently used, not held, until `in_use + need <= cap`. `None` when it cannot.
    pub fn evicted(&self) -> Option<Vec<usize>> {
        let mut tick: Vec<u64> = (0..self.sizes.len() as u64).collect();
        let mut t = self.sizes.len() as u64;
        for &i in &self.touches {
            tick[i] = t;
            t += 1;
        }
        let mut alive: Vec<bool> = vec![true; self.sizes.len()];
        let mut used: usize = self.sizes.iter().sum();
        let mut out = Vec::new();
        while used + self.need > self.cap {
            let victim = (0..self.sizes.len()).filter(|&i| alive[i] && !self.held.contains(&i)).min_by_key(|&i| tick[i]);
            match victim {
                Some(v) => {
                    alive[v] = false;
                    used -= self.sizes[v];
                    out.push(v);
                }
                None => return None,
            }
        }
        Some(out)
    }
}

/// `MirrorScope` nesting: `levels[k]` views are published while scope `k` lives. When scope `k`
/// ends, exactly the views of levels `k..` are forgotten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeSpec {
    pub levels: Vec<usize>,
    pub len: usize,
}
impl ScopeSpec {
    /// Views still registered after scope `k` (0-based) has ended.
    pub fn alive_after_end_of(&self, k: usize) -> usize {
        self.levels[..k.min(self.levels.len())].iter().sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginTy {
    Fresh,
    Seeded,
    Stored,
    Derived,
}
/// `uploads` of the same host bytes with one origin (a digest seen again). `reused` model:
/// Fresh counts from the 2nd use; Seeded never; Stored only past `K_MAX_OPENINGS = 6` uses;
/// Derived (`adopt`) never. Seen-sets are per origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecretUse {
    pub origin: OriginTy,
    pub uploads: usize,
    pub len: usize,
    /// All-zero host bytes (counts `zero`).
    pub zero: bool,
}
pub const K_MAX_OPENINGS: usize = 6;
impl SecretUse {
    pub fn expect_reused(&self) -> usize {
        match self.origin {
            OriginTy::Fresh => self.uploads.saturating_sub(1),
            OriginTy::Stored => self.uploads.saturating_sub(K_MAX_OPENINGS),
            OriginTy::Seeded | OriginTy::Derived => 0,
        }
    }
    pub fn expect_zero(&self) -> bool {
        self.zero && self.len > 0
    }
    pub fn host(&self, seed: u64) -> Vec<u8> {
        if self.zero { vec![0; self.len * 8] } else { ElemTy::B.host_bytes(self.len, Fill::Rand, seed) }
    }
}
/// A `Class::Secret` view offered to `publish`: refused and counted `mismatched`; a view that
/// outlives its `SecretBuf` also counts `mismatched`. `DevView::class()` after `view()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecretMisuse {
    PublishSecretView,
    ViewOutlivesBuf,
    AdoptThenPublish,
    ClassOfViews,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    RoundTrip(RoundTrip),
    Cap(CapSpec),
    Drop(DropSpec),
    Fault(FaultSpec),
    Reuse(ReuseSpec),
    Lru(LruSpec),
    Scope(ScopeSpec),
    Secret(SecretUse),
    Misuse(SecretMisuse),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub const RT_LENGTHS: [usize; 6] = [0, 1, 7, 4095, 4096, (1 << 20) + 3];
/// Box only.
pub const RT_LENGTHS_BIG: [usize; 4] = [(1 << 22) - 1, 1 << 22, (1 << 22) + 1, (1 << 24) + 5];

pub const CAP_SMALL: usize = 1 << 20;
/// `ZKML_ARENA_MAX_BYTES` of the pressure gate.
pub const CAP_64M: usize = 64 << 20;

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut push = |name: String, class: &'static str, kind: Kind| out.push(Case { name, class, kind });
    // round trips: every DevElem x class x length x value class
    for &elem in ELEMS.iter() {
        for &class in CLASSES.iter() {
            for &len in RT_LENGTHS.iter() {
                let fills: &[Fill] = if len >= 4095 { &[Fill::Rand, Fill::PMinus1] } else { &[Fill::Rand, Fill::Zero, Fill::PMinus1, Fill::Edges] };
                for &fill in fills {
                    push(
                        format!("k2/roundtrip/{elem:?}/{class:?}/n{len}/{}", fill.tag()),
                        "roundtrip",
                        Kind::RoundTrip(RoundTrip { elem, len, class, fill, seed: SEEDS[0] }),
                    );
                }
            }
        }
    }
    // cap - 1, cap, cap + 1 bytes (nothing else held), small cap and the 64 MiB gate cap
    for &cap in &[CAP_SMALL, CAP_64M] {
        for &class in CLASSES.iter() {
            for req in [cap - 1, cap, cap + 1] {
                push(
                    format!("k2/cap/{class:?}/cap{cap}/req{req}"),
                    "cap",
                    Kind::Cap(CapSpec { cap, held: vec![], req, class }),
                );
            }
        }
        // with something held
        let h = cap / 2;
        for (hk, tag) in [(Held::InUse, "inuse"), (Held::Mirror, "mirror")] {
            for req in [cap - h - 1, cap - h, cap - h + 1, cap] {
                push(
                    format!("k2/cap/held_{tag}/cap{cap}/req{req}"),
                    "cap",
                    Kind::Cap(CapSpec { cap, held: vec![(h, hk), (h, Held::InUse)], req, class: ClassTy::Work }),
                );
            }
        }
        // in-use and mirror blocks together: only the mirrors go
        push(
            format!("k2/cap/mixed/cap{cap}"),
            "cap",
            Kind::Cap(CapSpec {
                cap,
                held: vec![(cap / 4, Held::InUse), (cap / 4, Held::Mirror), (cap / 2, Held::InUse)],
                req: cap / 4,
                class: ClassTy::Work,
            }),
        );
    }
    // drop on a worker thread
    for &view in &[false, true] {
        for &threads in &[1usize, 2, 8] {
            push(format!("k2/drop_worker/view{}/t{threads}", view as u8), "drop", Kind::Drop(DropSpec { elem: ElemTy::B, len: 4097, view, threads }));
        }
    }
    // a forced error at each FFI step
    for &step in STEPS.iter() {
        for &class in CLASSES.iter() {
            for &len in &[1usize, 4096, (1 << 20) + 3] {
                push(
                    format!("k2/fault/{step:?}/{class:?}/n{len}"),
                    "fault",
                    Kind::Fault(FaultSpec { step, elem: ElemTy::B, len, class }),
                );
            }
        }
    }
    // mirror address reuse: equal fingerprint (unsampled limb) and a different one (sampled limb)
    for &elem in &[ElemTy::B, ElemTy::U64, ElemTy::I64] {
        for &len in &[1usize, 2, 63, 64, 65, 255, 4096, 70001] {
            push(format!("k2/reuse/{elem:?}/n{len}/same"), "reuse", Kind::Reuse(ReuseSpec { elem, len, flip_at: None, fp_equal: true, seed: SEEDS[0] }));
            if let Some(i) = first_unread(len) {
                push(format!("k2/reuse/{elem:?}/n{len}/flip_unread{i}"), "reuse", Kind::Reuse(ReuseSpec { elem, len, flip_at: Some(i), fp_equal: true, seed: SEEDS[0] }));
            }
            if let Some(i) = an_interior_read(len) {
                push(format!("k2/reuse/{elem:?}/n{len}/flip_read{i}"), "reuse", Kind::Reuse(ReuseSpec { elem, len, flip_at: Some(i), fp_equal: false, seed: SEEDS[0] }));
            }
            for (i, tag) in [(0usize, "first"), (len.wrapping_sub(1), "last")] {
                if i < len {
                    push(format!("k2/reuse/{elem:?}/n{len}/flip_{tag}"), "reuse", Kind::Reuse(ReuseSpec { elem, len, flip_at: Some(i), fp_equal: false, seed: SEEDS[0] }));
                }
            }
        }
    }
    // i64 value classes in the mirror
    // (fills of i64 hold i64::MIN, -1, 0, 1, i64::MAX through `i64_edges()`)
    // LRU order under a cap
    let m = 16usize << 20;
    for (name, sizes, touches, held, need) in [
        ("fifo", vec![m, m, m, m], vec![], vec![], m),
        ("touch_first", vec![m, m, m, m], vec![0], vec![], m),
        ("touch_all_rev", vec![m, m, m, m], vec![3, 2, 1, 0], vec![], 2 * m),
        ("held_oldest", vec![m, m, m, m], vec![], vec![0], m),
        ("held_all_but_one", vec![m, m, m, m], vec![], vec![0, 1, 2], m),
        ("cannot_fit", vec![m, m, m, m], vec![], vec![0, 1, 2, 3], m),
        ("mixed_sizes", vec![m, m / 2, 2 * m, m / 4], vec![1], vec![], 3 * m),
        ("exact_fit", vec![m, m, m, m], vec![], vec![], 0),
    ] {
        let cap = if name == "exact_fit" { sizes.iter().sum() } else { CAP_64M };
        push(format!("k2/lru/{name}"), "lru", Kind::Lru(LruSpec { sizes, touches, held, cap, need }));
    }
    // nested scopes
    for levels in [vec![2usize], vec![1, 1], vec![3, 0, 2], vec![1, 1, 1, 1], vec![0, 0, 4]] {
        let tag = levels.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("_");
        push(format!("k2/scope/{tag}"), "scope", Kind::Scope(ScopeSpec { levels, len: 4097 }));
    }
    // SecretBuf: reuse counting per origin, zero, misuse
    for &origin in &[OriginTy::Fresh, OriginTy::Seeded, OriginTy::Stored, OriginTy::Derived] {
        for &uploads in &[1usize, 2, 3, K_MAX_OPENINGS, K_MAX_OPENINGS + 1, K_MAX_OPENINGS + 2] {
            push(format!("k2/secret/{origin:?}/up{uploads}"), "secret", Kind::Secret(SecretUse { origin, uploads, len: 257, zero: false }));
        }
        push(format!("k2/secret/{origin:?}/zero"), "secret", Kind::Secret(SecretUse { origin, uploads: 1, len: 257, zero: true }));
    }
    for &len in &[1usize, 7, 4095, 4096] {
        push(format!("k2/secret/Fresh/len{len}"), "secret", Kind::Secret(SecretUse { origin: OriginTy::Fresh, uploads: 2, len, zero: false }));
    }
    for &mis in &[SecretMisuse::PublishSecretView, SecretMisuse::ViewOutlivesBuf, SecretMisuse::AdoptThenPublish, SecretMisuse::ClassOfViews] {
        push(format!("k2/misuse/{mis:?}"), "misuse", Kind::Misuse(mis));
    }
    out
}

/// Box only: the larger lengths.
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for &elem in &[ElemTy::B, ElemTy::E, ElemTy::U8] {
        for &len in RT_LENGTHS_BIG.iter() {
            for &class in &[ClassTy::Work, ClassTy::Persist] {
                out.push(Case {
                    name: format!("k2/roundtrip/{elem:?}/{class:?}/n{len}/rand"),
                    class: "roundtrip",
                    kind: Kind::RoundTrip(RoundTrip { elem, len, class, fill: Fill::Rand, seed: SEEDS[0] }),
                });
            }
        }
    }
    out
}

/// `i64` values for the mirror and the `tab.t` / `rho` entries.
pub fn i64_edges() -> Vec<i64> {
    vec![i64::MIN, -1, 0, 1, i64::MAX]
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 400, "{}", c.len());
        assert_eq!(c, cases());
        assert!(first_dup(&c.iter().map(|x| x.name.clone()).collect::<Vec<_>>()).is_none(), "{:?}", first_dup(&c.iter().map(|x| x.name.clone()).collect::<Vec<_>>()));
        let b = big_cases();
        assert!(!b.is_empty() && first_dup(&b.iter().map(|x| x.name.clone()).collect::<Vec<_>>()).is_none());
        for k in ["roundtrip", "cap", "drop", "fault", "reuse", "lru", "scope", "secret", "misuse"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
    }

    #[test]
    fn round_trips_cover_every_elem_class_and_length() {
        let c = cases();
        let rt: Vec<&RoundTrip> = c.iter().filter_map(|x| if let Kind::RoundTrip(s) = &x.kind { Some(s) } else { None }).collect();
        for e in ELEMS {
            for k in CLASSES {
                assert!(rt.iter().any(|s| s.elem == e && s.class == k), "{e:?} {k:?}");
            }
        }
        for n in [0usize, 1, 7, 4095, 4096, (1 << 20) + 3] {
            assert!(rt.iter().any(|s| s.len == n), "n{n}");
        }
        for s in rt.iter().filter(|s| s.len <= 4096) {
            assert_eq!(s.host().len(), s.len * s.elem.bytes());
            assert_eq!(s.host(), s.host());
        }
        // value classes: all-zero and all-(p-1) limbs
        let z = RoundTrip { elem: ElemTy::B, len: 5, class: ClassTy::Work, fill: Fill::Zero, seed: 1 }.host();
        assert!(z.iter().all(|&b| b == 0));
        let m = RoundTrip { elem: ElemTy::B, len: 2, class: ClassTy::Work, fill: Fill::PMinus1, seed: 1 }.host();
        assert_eq!(&m[..8], &(P - 1).to_le_bytes());
        let e = RoundTrip { elem: ElemTy::E, len: 1, class: ClassTy::Work, fill: Fill::PMinus1, seed: 1 }.host();
        assert_eq!((&e[..8], &e[8..]), (&(P - 1).to_le_bytes()[..], &(P - 1).to_le_bytes()[..]));
        // the layout sizes match the device (B 8, E 16, S 16, Digest 32)
        assert_eq!(ELEMS.map(|e| e.bytes()), [8, 16, 16, 8, 4, 8, 1, 32]);
        assert!(big_cases().iter().any(|x| matches!(&x.kind, Kind::RoundTrip(s) if s.len == (1 << 24) + 5)));
    }

    #[test]
    fn cap_model_orders_the_reclaim() {
        let c = cases();
        let caps: Vec<&CapSpec> = c.iter().filter_map(|x| if let Kind::Cap(s) = &x.kind { Some(s) } else { None }).collect();
        for cap in [CAP_SMALL, CAP_64M] {
            let at = |req: usize| caps.iter().find(|s| s.cap == cap && s.held.is_empty() && s.req == req).unwrap();
            assert_eq!(at(cap - 1).expect(), Expect::Ok);
            assert_eq!(at(cap).expect(), Expect::Ok);
            assert_eq!(at(cap + 1).expect(), Expect::OverCap);
        }
        // half the cap held by a freeable block and half by an in-use block: a request of the
        // whole half fits only when the freeable one can go, and one above it never fits
        let full = |hk: Held, req: usize| CapSpec { cap: 100, held: vec![(50, hk), (50, Held::InUse)], req, class: ClassTy::Work }.expect();
        assert_eq!(full(Held::Mirror, 50), Expect::Ok);
        assert_eq!(full(Held::InUse, 50), Expect::OverCap);
        assert_eq!(full(Held::Mirror, 51), Expect::OverCap);
        // the cases hold both outcomes
        assert!(caps.iter().any(|s| s.expect() == Expect::Ok) && caps.iter().any(|s| s.expect() == Expect::OverCap));
        assert!(caps.iter().any(|s| !s.held.is_empty() && s.held.iter().all(|h| h.1 == Held::InUse) && s.expect() == Expect::OverCap));
        assert!(caps.iter().any(|s| s.held.iter().any(|h| h.1 == Held::Mirror && s.expect() == Expect::Ok && s.in_use() + s.req > s.cap)));
    }

    #[test]
    fn fingerprint_reads_match_the_pin_function() {
        use crate::sumcheck_ext::resident_fingerprint;
        for len in [1usize, 2, 63, 64, 65, 255, 4096, 70001] {
            let base: Vec<B> = fill_b(Fill::Rand, len, 7);
            let f0 = resident_fingerprint(&base);
            let mut seen_unread = false;
            for i in (0..len).step_by(if len > 5000 { 97 } else { 1 }).chain([0usize, len - 1]) {
                let mut v = base.clone();
                v[i] = b_of(raw_b(v[i]) ^ 1);
                let changed = resident_fingerprint(&v) != f0;
                assert_eq!(changed, fp_reads(len, i), "len {len} index {i}");
                seen_unread |= !changed;
            }
            // below 65 elements every index is read, so a flip there always changes the fingerprint
            if len <= 64 {
                assert!(!seen_unread && first_unread(len).is_none());
            }
        }
        assert!(first_unread(4096).is_some() && an_interior_read(4096).is_some());
        // the reuse cases hold both classes: equal fingerprint with a changed limb, and a changed one
        let c = cases();
        let rs: Vec<&ReuseSpec> = c.iter().filter_map(|x| if let Kind::Reuse(s) = &x.kind { Some(s) } else { None }).collect();
        assert!(rs.iter().any(|s| s.flip_at.is_some() && s.fp_equal), "address reuse with an equal fingerprint");
        assert!(rs.iter().any(|s| s.flip_at.is_some() && !s.fp_equal), "one flipped limb that changes it");
        assert!(rs.iter().any(|s| s.flip_at.is_none()));
        for s in rs.iter().filter(|s| s.flip_at.is_some()) {
            assert_eq!(s.fp_equal, !fp_reads(s.len, s.flip_at.unwrap()), "{s:?}");
        }
        for e in [ElemTy::B, ElemTy::U64, ElemTy::I64] {
            assert!(rs.iter().any(|s| s.elem == e), "{e:?}");
        }
        assert_eq!(i64_edges(), vec![i64::MIN, -1, 0, 1, i64::MAX]);
    }

    #[test]
    fn lru_model_evicts_in_access_order() {
        let c = cases();
        let l = |name: &str| {
            c.iter()
                .find_map(|x| match &x.kind {
                    Kind::Lru(s) if x.name == format!("k2/lru/{name}") => Some(s.clone()),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(l("fifo").evicted(), Some(vec![0]));
        // a touch moves a view to the back, so the next oldest goes
        assert_eq!(l("touch_first").evicted(), Some(vec![1]));
        assert_eq!(l("touch_all_rev").evicted(), Some(vec![3, 2]));
        assert_eq!(l("held_oldest").evicted(), Some(vec![1]));
        assert_eq!(l("held_all_but_one").evicted(), Some(vec![3]));
        assert_eq!(l("cannot_fit").evicted(), None);
        assert_eq!(l("exact_fit").evicted(), Some(vec![]));
        assert!(l("mixed_sizes").evicted().is_some());
        // 3 views of 4 held across the pressure: a held view is never in the order
        for x in &c {
            if let Kind::Lru(s) = &x.kind {
                if let Some(ev) = s.evicted() {
                    assert!(ev.iter().all(|i| !s.held.contains(i)), "{}", x.name);
                }
            }
        }
    }

    #[test]
    fn scopes_and_secret_counts() {
        let s = ScopeSpec { levels: vec![3, 0, 2], len: 8 };
        assert_eq!((s.alive_after_end_of(2), s.alive_after_end_of(1), s.alive_after_end_of(0)), (3, 3, 0));
        let u = |o, n| SecretUse { origin: o, uploads: n, len: 4, zero: false }.expect_reused();
        assert_eq!(u(OriginTy::Fresh, 1), 0);
        assert_eq!(u(OriginTy::Fresh, 2), 1);
        assert_eq!(u(OriginTy::Fresh, 5), 4);
        assert_eq!(u(OriginTy::Seeded, 9), 0);
        assert_eq!(u(OriginTy::Stored, K_MAX_OPENINGS), 0);
        assert_eq!(u(OriginTy::Stored, K_MAX_OPENINGS + 1), 1);
        assert_eq!(u(OriginTy::Derived, 9), 0);
        assert!(SecretUse { origin: OriginTy::Fresh, uploads: 1, len: 4, zero: true }.expect_zero());
        assert!(!SecretUse { origin: OriginTy::Fresh, uploads: 1, len: 0, zero: true }.expect_zero());
        let c = cases();
        let su: Vec<&SecretUse> = c.iter().filter_map(|x| if let Kind::Secret(s) = &x.kind { Some(s) } else { None }).collect();
        for o in [OriginTy::Fresh, OriginTy::Seeded, OriginTy::Stored, OriginTy::Derived] {
            assert!(su.iter().any(|s| s.origin == o && s.expect_reused() == 0) );
        }
        assert!(su.iter().any(|s| s.origin == OriginTy::Stored && s.expect_reused() > 0));
        assert!(su.iter().any(|s| s.origin == OriginTy::Fresh && s.expect_reused() > 0));
        assert!(su.iter().any(|s| s.zero));
        assert_eq!(SecretUse { origin: OriginTy::Fresh, uploads: 1, len: 3, zero: false }.host(1), SecretUse { origin: OriginTy::Fresh, uploads: 9, len: 3, zero: false }.host(1));
        // the scope cases name nested scopes
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Scope(s) if s.levels.len() >= 3)));
    }

    #[test]
    fn faults_cover_every_step_and_class() {
        let c = cases();
        let fs: Vec<&FaultSpec> = c.iter().filter_map(|x| if let Kind::Fault(s) = &x.kind { Some(s) } else { None }).collect();
        for st in STEPS {
            for k in CLASSES {
                assert!(fs.iter().any(|s| s.step == st && s.class == k), "{st:?} {k:?}");
            }
        }
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Drop(s) if s.view && s.threads > 1)));
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Misuse(SecretMisuse::PublishSecretView))));
    }
}
