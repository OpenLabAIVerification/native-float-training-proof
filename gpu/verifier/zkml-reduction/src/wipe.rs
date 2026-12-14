//! Zeroing of secret host buffers (R-SC3): volatile stores the optimiser
//! keeps, over the whole capacity, with a debug read-back counter.

use std::cell::Cell;
use std::sync::atomic::{compiler_fence, Ordering};

thread_local! {
    static CHECKED: Cell<u64> = const { Cell::new(0) };
    static DIRTY: Cell<u64> = const { Cell::new(0) };
}

/// Debug read-backs made on this thread after a scrub, and how many of them
/// found a nonzero byte. Counted with `debug_assertions` and in this crate's
/// own tests.
pub fn readback() -> (u64, u64) {
    (CHECKED.with(Cell::get), DIRTY.with(Cell::get))
}

const CHUNK: usize = 4 << 20;

fn zero_bytes(p: usize, n: usize) {
    // Head bytes to the word boundary, whole words, tail bytes.
    let head = ((8 - p % 8) % 8).min(n);
    let words = (n - head) / 8;
    for i in 0..head {
        // SAFETY: inside the allocation of the vector being wiped.
        unsafe { std::ptr::write_volatile((p + i) as *mut u8, 0) };
    }
    for i in 0..words {
        // SAFETY: as above, 8-aligned by the head step.
        unsafe { std::ptr::write_volatile((p + head + 8 * i) as *mut u64, 0) };
    }
    for i in head + 8 * words..n {
        // SAFETY: as above.
        unsafe { std::ptr::write_volatile((p + i) as *mut u8, 0) };
    }
}

/// The zero-write of `scrub_vec` with no read-back count (the callers count on their own thread).
fn zero_vec<T: Copy>(v: &mut Vec<T>) {
    let p = v.as_mut_ptr() as usize;
    let n = v.capacity() * std::mem::size_of::<T>();
    if n >= 2 * CHUNK {
        use rayon::prelude::*;
        (0..n.div_ceil(CHUNK)).into_par_iter().for_each(|c| zero_bytes(p + c * CHUNK, CHUNK.min(n - c * CHUNK)));
    } else {
        zero_bytes(p, n);
    }
    compiler_fence(Ordering::SeqCst);
}

/// The debug read-back of a scrubbed vector (counted on this thread).
fn read_back<T: Copy>(v: &[T]) {
    if cfg!(any(debug_assertions, test)) {
        CHECKED.with(|c| c.set(c.get() + 1));
        if !is_zero(v) {
            DIRTY.with(|c| c.set(c.get() + 1));
        }
    }
}

/// Zero the whole capacity of `v` (spare words too), in parallel for large
/// buffers. The length stays, so a test can read the words back as 0.
pub fn scrub_vec<T: Copy>(v: &mut Vec<T>) {
    zero_vec(v);
    read_back(v);
}

/// `scrub_vec` over many vectors: the vectors are zeroed in parallel (the same words, by the same zero-write), then each is
/// read back on the calling thread (the debug counters are per thread, so the workers do not count).
pub fn scrub_vecs<T: Copy + Send>(vs: &mut [&mut Vec<T>]) {
    use rayon::prelude::*;
    vs.par_iter_mut().for_each(|v| zero_vec(v));
    for v in vs.iter() {
        read_back(v);
    }
}

/// `ZKML_SCRUBW`: scrubs of dropped secret columns run on a worker thread
/// (default off). A job zeroes its columns and then frees them; `drain` waits
/// for it (proof end, abort).
pub fn scrub_worker_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZKML_SCRUBW").map(|v| v == "1").unwrap_or(false))
}

/// Jobs sent to the scrub worker since process start.
pub fn jobs() -> u64 {
    JOBS.load(Ordering::Relaxed)
}
static JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

type Job = Box<dyn FnOnce() + Send>;
static PENDING: (std::sync::Mutex<usize>, std::sync::Condvar) = (std::sync::Mutex::new(0), std::sync::Condvar::new());

fn worker() -> &'static std::sync::mpsc::SyncSender<Job> {
    static W: std::sync::OnceLock<std::sync::mpsc::SyncSender<Job>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(1);
        std::thread::Builder::new()
            .name("scrub".into())
            .spawn(move || {
                for job in rx {
                    // A failed scrub leaves secrets in freed memory: stop the process.
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
                        std::process::abort();
                    }
                    let mut g = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
                    *g -= 1;
                    PENDING.1.notify_all();
                }
            })
            .expect("scrub worker thread");
        tx
    })
}

/// Waits until no scrub job is queued or running.
pub fn drain() {
    let mut g = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
    while *g > 0 {
        g = PENDING.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Runs `job` on the scrub worker. At most one job is outstanding: this waits for
/// the previous one, so deferred columns never pile up in host memory.
pub fn defer(job: impl FnOnce() + Send + 'static) {
    drain();
    JOBS.fetch_add(1, Ordering::Relaxed);
    *PENDING.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    worker().send(Box::new(job)).expect("scrub worker is gone");
}

/// The `len` words of `v` read back as 0.
pub fn is_zero<T: Copy>(v: &[T]) -> bool {
    let p = v.as_ptr() as *const u8;
    // SAFETY: inside the slice; the types used here are plain integers.
    (0..std::mem::size_of_val(v)).all(|i| unsafe { std::ptr::read_volatile(p.add(i)) } == 0)
}

/// A `Vec` of secret plain words, zeroed when it drops (also on a panic
/// unwind and on every early return).
pub struct SecretVec<T: Copy>(Vec<T>);

impl<T: Copy> SecretVec<T> {
    pub fn new(v: Vec<T>) -> Self {
        SecretVec(v)
    }

    /// An empty vector with its final capacity: `push` never reallocates.
    pub fn with_capacity(n: usize) -> Self {
        SecretVec(Vec::with_capacity(n))
    }

    /// Append within the capacity. A reallocation would free the old buffer
    /// unscrubbed, so a full vector is refused.
    pub fn push(&mut self, x: T) {
        assert!(self.0.len() < self.0.capacity(), "SecretVec::push: capacity reached (no reallocation)");
        self.0.push(x);
    }

    /// The vector, for a holder that scrubs it itself.
    pub fn into_inner(mut self) -> Vec<T> {
        std::mem::take(&mut self.0)
    }
}

/// A slice only: no `Vec` method can reallocate and leak the old buffer.
impl<T: Copy> std::ops::Deref for SecretVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Copy> std::ops::DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Copy> Drop for SecretVec<T> {
    fn drop(&mut self) {
        scrub_vec(&mut self.0);
    }
}

/// Columns of secret plain words, each zeroed when the set drops.
pub struct SecretCols<T: Copy>(Vec<Vec<T>>);

impl<T: Copy> SecretCols<T> {
    pub fn new(v: Vec<Vec<T>>) -> Self {
        SecretCols(v)
    }
}

impl<T: Copy> std::ops::Deref for SecretCols<T> {
    type Target = Vec<Vec<T>>;
    fn deref(&self) -> &Vec<Vec<T>> {
        &self.0
    }
}

impl<T: Copy> Drop for SecretCols<T> {
    fn drop(&mut self) {
        self.0.iter_mut().for_each(scrub_vec);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wipe reaches the spare capacity, odd sizes and the parallel path.
    #[test]
    fn scrub_vec_zeroes_to_capacity() {
        let mut a: Vec<u64> = vec![u64::MAX; (1 << 21) + 5];
        a.truncate(10);
        let mut b: Vec<u8> = vec![0xAB; 9_000_003];
        b.truncate(7);
        let mut c: Vec<i128> = vec![-1; 1 << 20];
        let (c0, d0) = readback();
        scrub_vec(&mut a);
        scrub_vec(&mut b);
        scrub_vec(&mut c);
        // SAFETY: the whole capacity was written by `vec!`, then zeroed.
        let all = |p: *const u8, n: usize| (0..n).all(|i| unsafe { p.add(i).read() } == 0);
        assert!(all(a.as_ptr() as *const u8, a.capacity() * 8));
        assert!(all(b.as_ptr(), b.capacity()));
        assert!(all(c.as_ptr() as *const u8, c.capacity() * 16));
        assert_eq!(readback(), (c0 + 3, d0));
    }

    /// A `SecretVec` that drops on a panic unwind is read back as 0 too.
    #[test]
    fn secret_vec_scrubs_on_unwind() {
        let (c0, d0) = readback();
        let r = std::panic::catch_unwind(|| {
            let _s = SecretVec::new(vec![7u64; 1000]);
            panic!("unwind with a live SecretVec");
        });
        assert!(r.is_err());
        assert_eq!(readback(), (c0 + 1, d0));
    }

    /// A `SecretVec` refuses a push past its capacity (no leaking reallocation).
    #[test]
    #[should_panic(expected = "capacity reached")]
    fn secret_vec_refuses_a_reallocating_push() {
        let mut b = SecretVec::with_capacity(2);
        (0..3).for_each(|_| b.push(1u64));
    }

    /// A dropped `SecretVec` is read back as 0 once per vector.
    #[test]
    fn secret_vec_drop_reads_back_zero() {
        let (c0, d0) = readback();
        {
            let _a = SecretVec::new(vec![7u64; 1000]);
            let mut b = SecretVec::with_capacity(1001);
            (0..1000).for_each(|_| b.push(9u32));
            b.push(1);
        }
        assert_eq!(readback(), (c0 + 2, d0));
    }

    /// A deferred scrub runs on the worker, zeroes the columns and `drain` waits for it.
    #[test]
    fn deferred_scrub_runs_and_drain_waits() {
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::sync::Arc;
        let done = Arc::new(AtomicBool::new(false));
        let nonzero = Arc::new(AtomicU64::new(u64::MAX));
        let (d2, n2) = (done.clone(), nonzero.clone());
        let v = vec![7u64; 3 << 20];
        defer(move || {
            let mut v = v;
            scrub_vec(&mut v);
            n2.store(v.iter().filter(|&&x| x != 0).count() as u64, Ordering::SeqCst);
            d2.store(true, Ordering::SeqCst);
        });
        drain();
        assert!(done.load(Ordering::SeqCst), "drain returned before the job ended");
        assert_eq!(nonzero.load(Ordering::SeqCst), 0);
    }
}
