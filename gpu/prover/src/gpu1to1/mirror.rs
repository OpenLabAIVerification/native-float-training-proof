//! The mirror registry.
//!
//! A twin that produces a host column may keep its device copy here, so the next
//! twin reads it with no upload. The host `Vec` stays the truth; a device copy is
//! a cache that can go away at any time.
//!
//! The registry is on only with `ZKML_1TO1_K2`. Off: `publish` drops the
//! copy, `lookup` finds nothing, `view_or_upload` always uploads. Slower, never
//! wrong. Key `(ptr, len, fingerprint, content hash, type)`: the hash covers
//! every byte, so a reused address with other bytes misses (the 64-sample
//! fingerprint alone served stale copies at 1x1024). Gate mode still compares
//! all bytes of a hit, which catches a twin that published a wrong device copy.

use crate::gpu1to1::core::{B, DevElem, DevErr, DevResult, E};
use crate::gpu1to1::k2::{Block, Class, DevBuf};
use std::any::TypeId;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

enum ViewSrc {
    /// A K2 block the view owns (shared by clones).
    Block(#[allow(dead_code)] Block),
    /// The pin's own device matrix (a resident tensor or a Ligero message).
    Matrix(Option<Arc<crate::gpu_ntt::GpuMatrix>>),
    /// A `SecretBuf` block; the token tells the owner a view is alive.
    Secret(#[allow(dead_code)] Arc<()>),
    /// A block owned elsewhere (`from_raw`): the owner outlives the view.
    Raw,
}

impl Drop for ViewSrc {
    fn drop(&mut self) {
        if let ViewSrc::Matrix(m) = self {
            if let Some(m) = m.take() {
                crate::gpu1to1::k2::release_matrix(m);
            }
        }
    }
}

/// A read-only device view, cheap to clone.
pub struct DevView<T: DevElem> {
    src: Arc<ViewSrc>,
    ptr: usize,
    len: usize,
    class: Class,
    _t: PhantomData<fn() -> T>,
}

// SAFETY: read-only; a last drop on a worker is deferred to the owner (k2).
unsafe impl<T: DevElem> Send for DevView<T> {}
// SAFETY: as above; `&DevView` gives only the pointer, never a device call.
unsafe impl<T: DevElem> Sync for DevView<T> {}

impl<T: DevElem> Clone for DevView<T> {
    fn clone(&self) -> Self {
        DevView { src: self.src.clone(), ptr: self.ptr, len: self.len, class: self.class, _t: PhantomData }
    }
}

impl<T: DevElem> DevView<T> {
    pub(crate) fn from_block(b: Block, len: usize, class: Class) -> Self {
        let ptr = b.ptr() as usize;
        DevView { src: Arc::new(ViewSrc::Block(b)), ptr, len, class, _t: PhantomData }
    }
    /// A view of device memory owned elsewhere; the caller keeps it alive.
    pub(crate) fn from_raw(ptr: usize, len: usize, class: Class) -> Self {
        DevView { src: Arc::new(ViewSrc::Raw), ptr, len, class, _t: PhantomData }
    }
    pub(crate) fn from_secret(ptr: usize, len: usize, token: Arc<()>) -> Self {
        DevView { src: Arc::new(ViewSrc::Secret(token)), ptr, len, class: Class::Secret, _t: PhantomData }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn ptr(&self) -> *const u64 {
        self.ptr as *const u64
    }
    /// The class of the block behind the view.
    pub fn class(&self) -> Class {
        self.class
    }
    /// True when the view keeps its own allocation alive.
    pub fn owns_storage(&self) -> bool {
        !matches!(*self.src, ViewSrc::Secret(_) | ViewSrc::Raw)
    }
}

// The registry. On only with ZKML_1TO1_K2 (K2 off = plain).

/// Map key: host address, length, 64-sample fingerprint, full content hash,
/// element type.
type Key = (usize, usize, u64, u64, TypeId);

struct Entry {
    src: Arc<ViewSrc>,
    ptr: usize,
    len: usize,
    class: Class,
    bytes: usize,
    tick: u64,
    scope: u64,
    site: Site,
}

/// The source line of a `publish`, `view_or_upload`, `forget` or `scope` call.
type Site = &'static Location<'static>;

/// Per call site: (calls, entries dropped or inserted, bytes).
#[derive(Default, Clone, Copy)]
struct SiteCount {
    calls: u64,
    entries: u64,
    bytes: u64,
}

struct Registry {
    map: HashMap<Key, Entry>,
    tick: u64,
    bytes: usize,
    peak: usize,
    inserts: HashMap<Site, SiteCount>,
    drops: HashMap<(&'static str, Site), SiteCount>,
}

static REG: Mutex<Option<Registry>> = Mutex::new(None);
/// Open scopes, innermost last, each with the thread that opened it: an entry
/// takes the innermost scope of its own thread (inserts run on the owner).
static SCOPES: Mutex<Vec<(std::thread::ThreadId, u64)>> = Mutex::new(Vec::new());
static NEXT_SCOPE: AtomicU64 = AtomicU64::new(1);
static STALE: AtomicU64 = AtomicU64::new(0);
static HASH_CALLS: AtomicU64 = AtomicU64::new(0);
static HASH_BYTES: AtomicU64 = AtomicU64::new(0);
static HASH_NS: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn on() -> bool {
    crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K2)
}

fn with_reg<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = lock(&REG);
    f(g.get_or_insert_with(|| Registry {
        map: HashMap::new(),
        tick: 0,
        bytes: 0,
        peak: 0,
        inserts: HashMap::new(),
        drops: HashMap::new(),
    }))
}

/// Counts one `forget` or scope end at `site` that dropped `gone`.
fn count_drop(r: &mut Registry, kind: &'static str, site: Site, gone: &[Entry]) {
    let c = r.drops.entry((kind, site)).or_default();
    c.calls += 1;
    c.entries += gone.len() as u64;
    c.bytes += gone.iter().map(|e| e.bytes as u64).sum::<u64>();
}

/// The fold of `sumcheck_ext::resident_fingerprint` over the packed 8-byte
/// words of each sample: for `B` it is that function (one canonical limb), for
/// `E` it folds (c0, c1), for `u64`/`i64` the raw limb (`i64 as u64`).
pub fn fingerprint<T: DevElem>(host: &[T]) -> u64 {
    let len = host.len();
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (len as u64);
    let stride = (len / 64).max(1);
    let mut buf = vec![0u8; T::BYTES.max(1)];
    let words = |i: usize, buf: &mut [u8]| -> Vec<u64> {
        T::pack(&host[i..i + 1], &mut buf[..T::BYTES]);
        buf[..T::BYTES]
            .chunks(8)
            .map(|c| {
                let mut a = [0u8; 8];
                a[..c.len()].copy_from_slice(c);
                u64::from_le_bytes(a)
            })
            .collect()
    };
    let mut i = 0usize;
    while i < len {
        for v in words(i, &mut buf) {
            h ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
            h = h.rotate_left(27).wrapping_mul(0x0000_0001_0000_01B3);
        }
        i += stride;
    }
    if len > 0 {
        for v in words(0, &mut buf) {
            h ^= v.rotate_left(13);
        }
        for v in words(len - 1, &mut buf) {
            h ^= v.rotate_left(41);
        }
    }
    h
}

/// A hash of every byte of `host`, on the workers in 64 KiB parts.
pub fn content_hash<T: DevElem>(host: &[T]) -> u64 {
    use rayon::prelude::*;
    use std::hash::Hasher;
    const PART: usize = 1 << 16;
    let t0 = std::time::Instant::now();
    // SAFETY: every `DevElem` is plain data with no padding.
    let bytes = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, std::mem::size_of_val(host)) };
    let sip = |b: &[u8]| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        h.write(b);
        h.finish()
    };
    let parts: Vec<u64> =
        if bytes.len() <= PART { vec![sip(bytes)] } else { bytes.par_chunks(PART).map(sip).collect() };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    h.write_usize(bytes.len());
    for x in parts {
        h.write_u64(x);
    }
    HASH_CALLS.fetch_add(1, Ordering::Relaxed);
    HASH_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    HASH_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    h.finish()
}

/// (calls, bytes, ns) of `content_hash` since start: its host cost.
pub fn hash_counts() -> (u64, u64, u64) {
    (HASH_CALLS.load(Ordering::Relaxed), HASH_BYTES.load(Ordering::Relaxed), HASH_NS.load(Ordering::Relaxed))
}

fn key_of<T: DevElem>(host: &[T]) -> Key {
    (host.as_ptr() as usize, host.len(), fingerprint(host), content_hash(host), TypeId::of::<T>())
}

/// Same address, length and type: the entries an insert replaces.
fn same_slot(a: &Key, b: &Key) -> bool {
    a.0 == b.0 && a.1 == b.1 && a.4 == b.4
}

fn view_of<T: DevElem>(e: &Entry) -> DevView<T> {
    DevView { src: e.src.clone(), ptr: e.ptr, len: e.len, class: e.class, _t: PhantomData }
}

/// Inserts `dev` under `key`; entries of the same address, length and type
/// (older contents) are dropped.
fn insert<T: DevElem>(host: &[T], key: Key, dev: DevBuf<T>, site: Site) -> Option<DevView<T>> {
    if dev.class() == Class::Secret {
        crate::gpu1to1::k2::count_mismatched("mirror.publish_secret");
        return None;
    }
    if dev.len() != host.len() {
        return None;
    }
    let bytes = dev.len() * T::BYTES;
    let scope = current_scope();
    let class = dev.class();
    let v = dev.view();
    let (src, ptr, len) = (v.src.clone(), v.ptr, v.len);
    let old = with_reg(|r| {
        let old = remove_where(r, |k, _| same_slot(k, &key));
        r.tick += 1;
        r.bytes += bytes;
        r.peak = r.peak.max(r.bytes);
        r.map.insert(key, Entry { src, ptr, len, class, bytes, tick: r.tick, scope, site });
        let c = r.inserts.entry(site).or_default();
        c.calls += 1;
        c.entries += 1;
        c.bytes += bytes as u64;
        old
    });
    drop(old);
    Some(v)
}

/// After the twin wrote `host`. Never a `Secret` buffer (counted `mismatched`).
#[track_caller]
pub fn publish<T: DevElem>(host: &[T], dev: DevBuf<T>) {
    if !on() {
        return;
    }
    if host.is_empty() {
        return;
    }
    let _ = insert(host, key_of(host), dev, Location::caller());
}

enum Found<T: DevElem> {
    Hit(DevView<T>),
    Miss,
    Stale,
}

fn find<T: DevElem>(host: &[T], key: &Key) -> Found<T> {
    let key = *key;
    let v = with_reg(|r| {
        r.tick += 1;
        let t = r.tick;
        r.map.get_mut(&key).map(|e| {
            e.tick = t;
            view_of::<T>(e)
        })
    });
    let Some(v) = v else { return Found::Miss };
    if crate::gpu1to1::flags::gate_mode() && !same_bytes(&v, host) {
        STALE.fetch_add(1, Ordering::Relaxed);
        let old = with_reg(|r| {
            let o = r.map.remove(&key);
            if let Some(e) = &o {
                r.bytes -= e.bytes;
            }
            o
        });
        drop(v);
        drop(old);
        return Found::Stale;
    }
    Found::Hit(v)
}

/// Gate mode: the view's device bytes equal the packed host slice.
fn same_bytes<T: DevElem>(v: &DevView<T>, host: &[T]) -> bool {
    let mut want = vec![0u8; host.len() * T::BYTES];
    T::pack(host, &mut want);
    let mut got = crate::backend::d2h_dest::<u8>(want.len());
    let r = crate::gpu1to1::k2::d2h_bytes(&mut got, v.ptr as *const std::ffi::c_void, "mirror::lookup");
    r.is_ok() && got == want
}

/// A hit, or `None`. Gate mode drops a stale entry (same key, other bytes).
pub fn lookup<T: DevElem>(host: &[T]) -> Option<DevView<T>> {
    if !on() || host.is_empty() {
        return None;
    }
    match find(host, &key_of(host)) {
        Found::Hit(v) => Some(v),
        Found::Miss | Found::Stale => None,
    }
}

/// `lookup`, else upload `host` (class `Work`) and publish it. A stale entry in
/// gate mode is `DevErr::Shape("stale mirror")`, so the twin falls back.
#[track_caller]
pub fn view_or_upload<T: DevElem>(host: &[T]) -> DevResult<DevView<T>> {
    view_or_upload_new(host).map(|(v, _)| v)
}

/// `view_or_upload`, and `true` when this call made the entry (a miss), so a
/// caller that is its only reader can `forget` it at its end.
#[track_caller]
pub(crate) fn view_or_upload_new<T: DevElem>(host: &[T]) -> DevResult<(DevView<T>, bool)> {
    if !on() || host.is_empty() {
        return Ok((DevBuf::upload(host, Class::Work)?.view(), false));
    }
    let key = key_of(host);
    match find(host, &key) {
        Found::Hit(v) => return Ok((v, false)),
        Found::Stale => return Err(DevErr::Shape("stale mirror")),
        Found::Miss => {}
    }
    let site = Location::caller();
    let b = DevBuf::upload(host, Class::Work)?;
    match insert(host, key, b, site) {
        Some(v) => Ok((v, true)),
        None => Err(DevErr::Shape("mirror: publish refused")),
    }
}

/// The pin's own device copy of a resident tensor, if it has one. No copy.
pub fn from_resident(d: &crate::gpu_pipeline::DeviceResident<B>) -> Option<DevView<B>> {
    d.device_handle().map(from_matrix)
}

/// The pin's resident message of a Ligero state (`gpu_msg`), as a view.
pub fn from_matrix(m: Arc<crate::gpu_ntt::GpuMatrix>) -> DevView<B> {
    let (ptr, len) = (m.dev_ptr() as usize, m.len_u64());
    DevView { src: Arc::new(ViewSrc::Matrix(Some(m))), ptr, len, class: Class::Persist, _t: PhantomData }
}

/// Drops every entry of `host` (any fingerprint).
#[track_caller]
pub fn forget<T: DevElem>(host: &[T]) {
    if !on() || host.is_empty() {
        return;
    }
    let (p, n, tid) = (host.as_ptr() as usize, host.len(), TypeId::of::<T>());
    let site = Location::caller();
    let gone = with_reg(|r| {
        let g = remove_where(r, |k, _| k.0 == p && k.1 == n && k.4 == tid);
        count_drop(r, "forget", site, &g);
        g
    });
    drop(gone);
}

/// `forget` for an owner of a generic field buffer (`LigeroProverState<F>`
/// drop): `B` and `E` slices; any other type has no entry.
#[track_caller]
pub(crate) fn forget_any<F: 'static>(host: &[F]) {
    let tid = TypeId::of::<F>();
    if tid == TypeId::of::<B>() {
        // SAFETY: `F` is `B` (same TypeId), so the slice is a `[B]`.
        forget(unsafe { std::slice::from_raw_parts(host.as_ptr() as *const B, host.len()) });
    } else if tid == TypeId::of::<E>() {
        // SAFETY: `F` is `E` (same TypeId), so the slice is a `[E]`.
        forget(unsafe { std::slice::from_raw_parts(host.as_ptr() as *const E, host.len()) });
    }
}

fn remove_where(r: &mut Registry, f: impl Fn(&Key, &Entry) -> bool) -> Vec<Entry> {
    let keys: Vec<Key> = r.map.iter().filter(|(k, e)| f(k, e)).map(|(k, _)| *k).collect();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        if let Some(e) = r.map.remove(&k) {
            r.bytes -= e.bytes;
            out.push(e);
        }
    }
    out
}

/// Drops unheld entries, least recently used first, until `need` bytes are
/// freed. Returns the bytes freed. Held views stay.
pub(crate) fn evict_lru(need: usize) -> usize {
    let gone = with_reg(|r| {
        let mut cand: Vec<(u64, Key)> =
            r.map.iter().filter(|(_, e)| Arc::strong_count(&e.src) == 1).map(|(k, e)| (e.tick, *k)).collect();
        cand.sort_unstable_by_key(|c| c.0);
        let (mut freed, mut out) = (0usize, Vec::new());
        for (_, k) in cand {
            if freed >= need {
                break;
            }
            if let Some(e) = r.map.remove(&k) {
                r.bytes -= e.bytes;
                freed += e.bytes;
                out.push(e);
            }
        }
        out
    });
    let freed = gone.iter().map(|e| e.bytes).sum();
    crate::gpu1to1::k2::count_evicted(gone.len() as u64);
    drop(gone);
    freed
}

/// Stale entries found in gate mode (same key, other bytes).
pub fn stale_count() -> u64 {
    STALE.load(Ordering::Relaxed)
}

/// Entries in the registry.
pub fn entries() -> usize {
    with_reg(|r| r.map.len())
}

/// RAII: every entry published while the scope lives is dropped when it ends.
/// Scopes nest; ends in any order; an end or `forget` of an entry already gone
/// is a no-op. The drop makes no CUDA call on a rayon worker (frees defer).
pub struct MirrorScope {
    #[allow(dead_code)]
    label: &'static str,
    id: u64,
    site: Site,
}

/// With K2 off, or on a rayon worker (no insert runs there), the scope is
/// inert (id 0): no registry, no pool.
#[track_caller]
pub fn scope(label: &'static str) -> MirrorScope {
    if !on() || crate::gpu1to1::k2::on_worker() {
        return MirrorScope { label, id: 0, site: Location::caller() };
    }
    let id = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    lock(&SCOPES).push((std::thread::current().id(), id));
    MirrorScope { label, id, site: Location::caller() }
}

impl Drop for MirrorScope {
    fn drop(&mut self) {
        if self.id == 0 {
            return;
        }
        lock(&SCOPES).retain(|&(_, s)| s != self.id);
        let (id, site) = (self.id, self.site);
        let gone = with_reg(|r| {
            let g = remove_where(r, |_, e| e.scope == id);
            count_drop(r, "scope", site, &g);
            g
        });
        drop(gone);
        if !crate::gpu1to1::k2::on_worker() {
            crate::gpu1to1::k2::trim_pool();
        }
    }
}

/// The innermost open scope of this thread, 0 if none.
pub(crate) fn current_scope() -> u64 {
    let me = std::thread::current().id();
    lock(&SCOPES).iter().rev().find(|(t, _)| *t == me).map_or(0, |&(_, s)| s)
}

/// True if `host` has an entry; unlike `lookup` it leaves the LRU tick alone.
#[cfg(test)]
pub(crate) fn peek<T: DevElem>(host: &[T]) -> bool {
    if !on() || host.is_empty() {
        return false;
    }
    let key = key_of(host);
    with_reg(|r| r.map.contains_key(&key))
}

pub fn bytes_held() -> usize {
    with_reg(|r| r.bytes)
}

/// Exit lines (gate logs), one per call site: `[1TO1-MIRROR] kind=insert
/// site= calls= bytes= live= live_bytes=`, then each `forget` and scope site
/// (`kind=forget|scope site= calls= dropped= dropped_bytes=`), then the total
/// (`kind=total live= live_bytes= peak_bytes=`, peak = most registry bytes).
pub(crate) fn print_exit_lines() {
    let lines = with_reg(|r| {
        let mut live: HashMap<Site, (u64, u64)> = HashMap::new();
        for e in r.map.values() {
            let l = live.entry(e.site).or_default();
            l.0 += 1;
            l.1 += e.bytes as u64;
        }
        let mut ins: Vec<(Site, SiteCount)> = r.inserts.iter().map(|(s, c)| (*s, *c)).collect();
        ins.sort_by_key(|(s, c)| (std::cmp::Reverse(live.get(s).map_or(0, |l| l.1)), std::cmp::Reverse(c.bytes)));
        let mut out: Vec<String> = ins
            .iter()
            .map(|(s, c)| {
                let l = live.get(s).copied().unwrap_or_default();
                format!(
                    "[1TO1-MIRROR] kind=insert site={}:{} calls={} bytes={} live={} live_bytes={}",
                    s.file(),
                    s.line(),
                    c.calls,
                    c.bytes,
                    l.0,
                    l.1
                )
            })
            .collect();
        let mut dr: Vec<(&'static str, Site, SiteCount)> = r.drops.iter().map(|((k, s), c)| (*k, *s, *c)).collect();
        dr.sort_by_key(|(k, s, _)| (*k, s.file(), s.line()));
        out.extend(dr.iter().map(|(k, s, c)| {
            format!(
                "[1TO1-MIRROR] kind={} site={}:{} calls={} dropped={} dropped_bytes={}",
                k,
                s.file(),
                s.line(),
                c.calls,
                c.entries,
                c.bytes
            )
        }));
        if !r.inserts.is_empty() {
            out.push(format!(
                "[1TO1-MIRROR] kind=total live={} live_bytes={} peak_bytes={}",
                r.map.len(),
                r.bytes,
                r.peak
            ));
        }
        out
    });
    for l in lines {
        eprintln!("{l}");
    }
}
