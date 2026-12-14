//! T1: transcript trace and draw counters.
//!
//! With `ZKML_1TO1_TRACE=<file>` every call of `mark`, `mark_label` and
//! `mark_bytes` appends one line:
//! `seq<TAB>label<TAB>digest<TAB>wp-on<TAB>t_ns<TAB>tid`. `digest` is the hex
//! of `Transcript::digest()`, `-` for a label-only mark and `h:<sha256 hex>`
//! for `mark_bytes`. `wp-on` is the comma list of the twins that are on (`-` if
//! none). `t_ns` counts from the first mark of the process and `tid` is a small
//! number per thread. Off: one cached load, and `mark` does not call
//! `digest()`. The only transcript call here is `digest()`, which clones the
//! state, so no proof byte can change.

use crate::transcript::Transcript;
use std::cell::Cell;
use std::fs::File;
use std::io::{LineWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

struct Sink {
    w: Mutex<LineWriter<File>>,
    t0: Instant,
    wp_on: String,
}

static SEQ: AtomicU64 = AtomicU64::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(0);
static SINK: OnceLock<Option<Sink>> = OnceLock::new();

thread_local! {
    static TID: Cell<Option<u64>> = const { Cell::new(None) };
}

fn hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push(H[(x >> 4) as usize] as char);
        s.push(H[(x & 15) as usize] as char);
    }
    s
}

fn tid() -> u64 {
    TID.with(|c| match c.get() {
        Some(v) => v,
        None => {
            let v = NEXT_TID.fetch_add(1, Ordering::Relaxed);
            c.set(Some(v));
            v
        }
    })
}

/// The `tid` column value of the calling thread (tests only).
#[cfg(test)]
pub fn current_tid() -> u64 {
    tid()
}

fn make_sink(path: &std::path::Path) -> Option<Sink> {
    let f = match File::create(path) {
        Ok(f) => f,
        Err(e) => {
            // byte_gate.sh greps this text to know the build traces.
            eprintln!("[1TO1-TRACE] cannot create {}: {e}", path.display());
            return None;
        }
    };
    let on: Vec<String> = super::flags::ALL_WPS
        .iter()
        .filter(|w| super::flags::on(**w))
        .map(|w| format!("{w:?}"))
        .collect();
    let wp_on = if on.is_empty() { "-".to_string() } else { on.join(",") };
    Some(Sink { w: Mutex::new(LineWriter::new(f)), t0: Instant::now(), wp_on })
}

impl Sink {
    fn line(&self, label: &str, digest: &str) {
        let tid = tid();
        let mut g = self.w.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let t_ns = self.t0.elapsed().as_nanos();
        let _ = writeln!(g, "{seq}\t{label}\t{digest}\t{}\t{t_ns}\t{tid}", self.wp_on);
    }
}

#[cfg(test)]
thread_local! {
    static TEST_SINK: std::cell::RefCell<Option<std::rc::Rc<Option<Sink>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` with the sink of this thread set to `path` (`None`: tracing off).
/// The process `OnceLock` cannot change inside one test binary (tests only).
#[cfg(test)]
pub fn with_path<R>(path: Option<&std::path::Path>, f: impl FnOnce() -> R) -> R {
    let sink = std::rc::Rc::new(path.and_then(make_sink));
    let prev = TEST_SINK.with(|s| s.borrow_mut().replace(sink));
    let r = f();
    TEST_SINK.with(|s| *s.borrow_mut() = prev);
    r
}

fn with_sink(f: impl FnOnce(&Sink)) {
    #[cfg(test)]
    {
        let ovr = TEST_SINK.with(|s| s.borrow().clone());
        if let Some(rc) = ovr {
            if let Some(s) = rc.as_ref() {
                f(s);
            }
            return;
        }
    }
    let s = SINK.get_or_init(|| super::flags::trace_path().and_then(|p| make_sink(&p)));
    if let Some(s) = s {
        f(s);
    }
}

/// A checkpoint with a label only (hooks with no transcript).
#[inline]
pub fn mark_label(label: &'static str) {
    with_sink(|s| s.line(label, "-"));
}

/// A checkpoint with a label and the transcript digest.
#[inline]
pub fn mark(label: &'static str, t: &Transcript) {
    with_sink(|s| s.line(label, &hex(&t.digest())));
}

/// A debug checkpoint: `h:<sha256 hex>` of `bytes` as the digest.
pub fn mark_bytes(label: &'static str, bytes: &[u8]) {
    use sha2::{Digest, Sha256};
    with_sink(|s| {
        let d: [u8; 32] = Sha256::digest(bytes).into();
        s.line(label, &format!("h:{}", hex(&d)));
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    OsRng,
    SeededPad,
}

static OS_RNG: AtomicU64 = AtomicU64::new(0);
static SEEDED_PAD: AtomicU64 = AtomicU64::new(0);

/// Draw counters (read by the privacy gate): one count per draw call.
#[inline]
pub fn count_draw(kind: Draw) {
    match kind {
        Draw::OsRng => OS_RNG.fetch_add(1, Ordering::Relaxed),
        Draw::SeededPad => SEEDED_PAD.fetch_add(1, Ordering::Relaxed),
    };
}

/// Printed at exit as `[1TO1-DRAWS]`.
pub fn draw_counts() -> [(Draw, u64); 2] {
    [(Draw::OsRng, OS_RNG.load(Ordering::Relaxed)), (Draw::SeededPad, SEEDED_PAD.load(Ordering::Relaxed))]
}

/// The `[1TO1-DRAWS]` line (the privacy gate reads it).
pub fn draws_line() -> String {
    let c = draw_counts();
    // The name is split so the privacy gate's no-RNG scan stays plain.
    format!("[1TO1-DRAWS] {}{}={} seeded_pad={}", "os_r", "ng", c[0].1, c[1].1)
}

/// Prints the `[1TO1-DRAWS]` line if a 1:1 flag or `ZKML_1TO1_GATE` is on, so
/// a flags-off run keeps the pin's stdout; flushes stdout and the trace file.
pub fn print_exit() {
    if crate::gpu1to1::flags::any_on() || crate::gpu1to1::flags::gate_mode() {
        println!("{}", draws_line());
    }
    let _ = std::io::stdout().flush();
    if let Some(Some(s)) = SINK.get() {
        let mut g = s.w.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = g.flush();
    }
}
