//! Trace of every absorb and squeeze on the port transcript `t` (feature
//! `fs_trace`, never in a shipping build). `ZKML_FS_TRACE=<path>` writes `<path>.<pid>`, one
//! tab-separated line per event: transcript id, kind, call site, byte length,
//! and for a squeeze the first 8 bytes of its digest. No proof byte moves.

use std::io::Write;
use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

static NEXT_ID: AtomicU32 = AtomicU32::new(0);
static SINK: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();

fn sink() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    SINK.get_or_init(|| {
        let mut p = std::env::var_os("ZKML_FS_TRACE")?;
        p.push(format!(".{}", std::process::id()));
        let f = std::fs::File::create(p).ok()?;
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            flush();
        });
        Some(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, f)))
    })
    .as_ref()
}

fn put(id: u32, kind: &str, site: &str, len: u64, dig: Option<&[u8]>) {
    let Some(s) = sink() else { return };
    let d = dig.map_or("-".to_string(), |d| d.iter().take(8).map(|b| format!("{b:02x}")).collect());
    let mut w = s.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(w, "{id}\t{kind}\t{site}\t{len}\t{d}");
}

fn site(l: &Location) -> String {
    let f = l.file();
    let f = f.rsplit_once("/src/").map_or(f, |(_, r)| r);
    format!("{f}:{}", l.line())
}

/// A new transcript: its id, and its init event (label length).
pub fn new_id(label: &[u8], l: &Location) -> u32 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    put(id, "init", &site(l), label.len() as u64, None);
    id
}

pub fn absorb(id: u32, kind: &str, l: &Location, len: usize) {
    put(id, kind, &site(l), len as u64, None);
}

pub fn squeeze(id: u32, kind: &str, l: &Location, coords: u32, digest: &[u8]) {
    put(id, kind, &site(l), u64::from(coords), Some(digest));
}

pub fn flush() {
    if let Some(Some(s)) = SINK.get() {
        let _ = s.lock().unwrap_or_else(|e| e.into_inner()).flush();
    }
}
