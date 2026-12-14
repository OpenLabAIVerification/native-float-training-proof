//! LEAK-gate seed hook (D-14S (b)). Feature `leak_gate_seed`, TEST BUILDS ONLY.
//! Written by MGLUE, not by the LEAK gate author.
//!
//! Every OS draw on the prove path takes `SHA256(base || site || counter)`
//! instead: `hash_pcs::os_rng` and `GpuSeed::fresh` (`c2p_gpu_seed_os`).
//! `base` is the 32 bytes of `ZKML_LEAK_GATE_SEED` (64 hex digits) or the
//! process override. The masks then are public: `run_row.sh` refuses a
//! MANIFEST with this feature. The seed never comes from the transcript.

use sha2::{Digest, Sha256};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

static OVERRIDE: Mutex<Option<[u8; 32]>> = Mutex::new(None);
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// The name of the environment variable that carries the base seed.
pub const ENV: &str = "ZKML_LEAK_GATE_SEED";

/// Set or clear the process override and restart the draw counter.
pub fn set_override(base: Option<[u8; 32]>) {
    *OVERRIDE.lock().unwrap() = base;
    COUNTER.store(0, SeqCst);
}

fn parse_hex(s: &str) -> Option<[u8; 32]> {
    let b = s.trim().as_bytes();
    if b.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let h = (b[2 * i] as char).to_digit(16)?;
        let l = (b[2 * i + 1] as char).to_digit(16)?;
        *o = (h * 16 + l) as u8;
    }
    Some(out)
}

fn base() -> [u8; 32] {
    if let Some(b) = *OVERRIDE.lock().unwrap() {
        return b;
    }
    let v = std::env::var(ENV).unwrap_or_else(|_| panic!("leak_gate_seed build: {ENV} is not set"));
    parse_hex(&v).unwrap_or_else(|| panic!("leak_gate_seed build: {ENV} must be 64 hex digits"))
}

/// The seed of the next OS draw at `site`.
pub fn next_seed(site: &str) -> [u8; 32] {
    let n = COUNTER.fetch_add(1, SeqCst);
    let mut h = Sha256::new();
    h.update(base());
    h.update(b"zkml-leak-gate-seed-v1");
    h.update((site.len() as u64).to_le_bytes());
    h.update(site.as_bytes());
    h.update(n.to_le_bytes());
    h.finalize().into()
}

/// Number of draws since the last `set_override`.
pub fn draws() -> u64 {
    COUNTER.load(SeqCst)
}
