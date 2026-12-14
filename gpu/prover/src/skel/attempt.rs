//! One seed per proof attempt (RZK M3 rules L1, L2, L5, L6): drawn on first
//! use, shared by the layers and `O_end`, wiped after `O_end` and on every
//! abort. The seed is secret: it is never printed or logged.
//!
//! T-SEED-8: SASS of the C2' kernels at 4f2c2201: no STL/LDL in any seed or
//! salt kernel on sm_90 and sm_120 (ZK7/seed_sass_sm90.txt, seed_sass_sm120.txt).

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
mod imp {
    use crate::c2p_gpu::GpuSeed;
    use std::sync::Mutex;

    static DANGLING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Wipe, then refuse if commitments were still alive (kept state not cleared, L2).
    pub fn wipe_strict() -> Result<(), String> {
        wipe()?;
        match dangling_at_last_wipe() {
            0 => Ok(()),
            n => Err(format!("{n} commitment(s) alive at the seed wipe: kept state not cleared")),
        }
    }

    /// Commitments that were alive at the last wipe (0 when kept state was cleared).
    pub fn dangling_at_last_wipe() -> usize {
        DANGLING.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Address of the leaked `Box<GpuSeed>`; 0 when no attempt is live.
    static CUR: Mutex<usize> = Mutex::new(0);

    static WIPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Test stand-in for ZKML_TEST_SEED_HEX: an env write races getenv (UB).
    #[cfg(all(test, feature = "c2p_test_seed"))]
    static TEST_SEED: Mutex<Option<[u8; 32]>> = Mutex::new(None);

    /// Pin the test seed of the next attempts (no env write).
    #[cfg(all(test, feature = "c2p_test_seed"))]
    pub fn set_test_seed(key: [u8; 32]) {
        *TEST_SEED.lock().unwrap_or_else(|e| e.into_inner()) = Some(key);
    }

    /// The attempt seed is process wide: a test's wipe frees another's borrow.
    #[cfg(test)]
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Hold for the whole test that starts, uses or wipes an attempt.
    #[cfg(test)]
    pub fn test_serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start a new proof attempt: allows a seed to be drawn again after a wipe.
    pub fn new_attempt() {
        WIPED.store(false, std::sync::atomic::Ordering::SeqCst);
        crate::skel::mask_audit::reset();
    }

    /// The attempt's seed (drawn on the first call of the attempt; refused after its wipe).
    pub fn seed() -> Result<&'static GpuSeed, String> {
        let mut g = CUR.lock().unwrap_or_else(|e| e.into_inner());
        if *g == 0 {
            if WIPED.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("a second seed in 1 attempt: the seed was wiped (new_attempt starts another)".into());
            }
            #[cfg(all(test, feature = "c2p_test_seed"))]
            let forced = *TEST_SEED.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(all(not(test), feature = "c2p_test_seed"))]
            let forced: Option<[u8; 32]> = None;
            #[cfg(feature = "c2p_test_seed")]
            let s = match (forced, std::env::var("ZKML_TEST_SEED_HEX")) {
                (Some(mut b), _) => GpuSeed::from_bytes_for_test(&mut b).map_err(|e| format!("test seed: {e:?}"))?,
                (None, Ok(h)) if h.len() == 64 => {
                    let mut b = [0u8; 32];
                    for (i, x) in b.iter_mut().enumerate() {
                        *x = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).map_err(|e| format!("ZKML_TEST_SEED_HEX: {e}"))?;
                    }
                    GpuSeed::from_bytes_for_test(&mut b).map_err(|e| format!("test seed: {e:?}"))?
                }
                _ => GpuSeed::fresh().map_err(|e| format!("no OS entropy or device seed: {e:?}"))?,
            };
            #[cfg(not(feature = "c2p_test_seed"))]
            let s = GpuSeed::fresh().map_err(|e| format!("no OS entropy or device seed: {e:?}"))?;
            *g = Box::into_raw(Box::new(s)) as usize;
        }
        // SAFETY: the box lives until `wipe`, which no borrower outlives.
        Ok(unsafe { &*(*g as *const GpuSeed) })
    }

    /// Wipe the attempt's seed (zero, read back, free). Ok when none is live.
    pub fn wipe() -> Result<(), String> {
        let mut g = CUR.lock().unwrap_or_else(|e| e.into_inner());
        let p = std::mem::take(&mut *g);
        if p == 0 {
            return Ok(());
        }
        WIPED.store(true, std::sync::atomic::Ordering::SeqCst);
        // Commitments still alive borrow a seed that is about to be freed (L2).
        let dangling = crate::c2p_gpu::live_commitments();
        DANGLING.store(dangling, std::sync::atomic::Ordering::SeqCst);
        if dangling != 0 {
            eprintln!("[SEED] {dangling} commitment(s) alive at the seed wipe (kept state not cleared)");
        }
        // SAFETY: `p` came from `Box::into_raw` in `seed` and is taken once.
        let s = unsafe { Box::from_raw(p as *mut GpuSeed) };
        s.wipe().map_err(|e| format!("{e:?}"))
    }

    pub fn live() -> bool {
        *CUR.lock().unwrap_or_else(|e| e.into_inner()) != 0
    }
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
mod imp {
    pub fn wipe() -> Result<(), String> {
        Ok(())
    }
    pub fn live() -> bool {
        false
    }
}

pub use imp::*;

/// Print the counters (`seed_probe` builds only; no value is printed).
pub fn report(tag: &str) {
    #[cfg(all(feature = "seed_probe", any(feature = "cuda", feature = "cuda_kernels")))]
    {
        let (m, z, b) = crate::c2p_gpu::seed_counters();
        let (dc, pr, fc) = crate::skel::full::zero_state_counters();
        eprintln!(
            "[SEED] {tag}: made {m} wiped_zero {z} wiped_nonzero {b} live {} dcache={dc} pin_ring={pr} front_cache={fc}",
            usize::from(live())
        );
    }
    #[cfg(not(all(feature = "seed_probe", any(feature = "cuda", feature = "cuda_kernels"))))]
    let _ = tag;
}

/// Wipe on every exit path of the prover (drop runs on a panic unwind).
pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        // Drop kept O_end commitments, PinRing, dcache, and front-cache before seed wipe (G-3/G-10/G-14).
        crate::skel::v4::end::drop_state();
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::c2p_gpu::drain_dcache();
        }
        crate::skel::full::evict_front_cache();
        if let Err(e) = wipe() {
            eprintln!("[SEED] {e}");
        }
        report("guard");
    }
}

/// Leave the process after the attempt's wipe (L6: no raw `process::exit`
/// after the seed is drawn).
pub fn exit(code: i32) -> ! {
    crate::skel::v4::end::drop_state();
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        crate::c2p_gpu::GpuCommitment::free_staging();
        crate::c2p_gpu::drain_dcache();
    }
    crate::skel::full::evict_front_cache();
    if let Err(e) = wipe() {
        eprintln!("[SEED] {e}");
    }
    report("exit");
    std::process::exit(code)
}

/// T-SEED-3: with `seed_probe` and `ZKML_TEST_ABORT_AT=<name>`, panic here so
/// the guard's unwind wipe is tested. No effect in a shipping build.
pub fn abort_point(name: &str) {
    #[cfg(feature = "seed_probe")]
    if std::env::var("ZKML_TEST_ABORT_AT").as_deref() == Ok(name) {
        panic!("[T-SEED] abort at {name}");
    }
    #[cfg(not(feature = "seed_probe"))]
    let _ = name;
}

#[cfg(all(test, any(feature = "cuda", feature = "cuda_kernels")))]
mod tests {
    use super::*;

    /// T-SEED-9: a commitment alive at the wipe is reported; none after it is dropped.
    #[test]
    fn kept_commitment_cleared_before_the_seed_wipe() {
        let _s = test_serial();
        let _ = wipe();
        new_attempt();
        use crate::c2p_gpu::GpuCommitment;
        use zkml_reduction::fasr_next::c2p::pcs::Shape;
        use zkml_reduction::fasr_next::c2p::{params::Params, pcs::CommitCfg};
        let seed = seed().expect("seed");
        let cfg = CommitCfg { layer: 1, oracle: 1, salted: false, zk: false, zk_e: false };
        let cells = vec![1u64; 1 << 12];
        let kept = GpuCommitment::commit(seed, &cells, Shape { log_n: 12, log_m: 3 }, cfg, &Params::SETTLED)
            .expect("commit");
        wipe().expect("wipe");
        assert_eq!(dangling_at_last_wipe(), 1, "a live commitment must be reported at the wipe");
        drop(kept);
        new_attempt();
        let seed2 = seed_again();
        let _ = seed2;
        wipe().expect("wipe 2");
        assert_eq!(dangling_at_last_wipe(), 0, "nothing alive: the second wipe reports 0");
    }

    fn seed_again() -> &'static crate::c2p_gpu::GpuSeed {
        seed().expect("fresh seed after a wipe")
    }
}

/// T-SEED-3: true when `ZKML_TEST_ABORT_AT=<name>` in a `seed_probe` build.
pub fn forced(name: &str) -> bool {
    #[cfg(feature = "seed_probe")]
    {
        return std::env::var("ZKML_TEST_ABORT_AT").as_deref() == Ok(name);
    }
    #[cfg(not(feature = "seed_probe"))]
    {
        let _ = name;
        false
    }
}
