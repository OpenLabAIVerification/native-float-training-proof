//! PORT-DEV: `ZKML_PORTDEV` moves port glue that downloads device values to
//! the host onto the device. Bit 1: batched sum-check from resident operands;
//! bit 2: device cache of the public rope tables. Default off, bytes equal.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

unsafe extern "C" {
    pub(crate) fn zkml_1to1_pdev_dot(
        ptrs: *const u64,
        m: usize,
        n: usize,
        nb: usize,
        part: *mut u64,
        out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
}

/// Calls served by the device batch seam.
pub(crate) static SEAM_CALLS: AtomicU64 = AtomicU64::new(0);
/// Rope table cache: hits, misses, full-hash re-checks.
pub(crate) static ROPE_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROPE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Refusals of the device batch seam before any transcript write, by cause:
/// 0 K3 off or n < 1, 1 wrong length, 2 no device handle or wrong size, 3 claimed sums,
/// 4 setup failure before round 1 (the host loop continued), 5 a hiding profile.
pub(crate) static REFUSED: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static PROFILE_LINE: AtomicU64 = AtomicU64::new(0);

const CAUSES: [&str; 6] = ["k3_off", "length", "no_handle", "claimed_sums", "setup", "profile"];

/// Counts one refused seam call and prints a named line a gate can count.
pub(crate) fn fell_back(cause: &str, detail: &str) {
    if let Some(i) = CAUSES.iter().position(|c| *c == cause) {
        REFUSED[i].fetch_add(1, Ordering::Relaxed);
    }
    eprintln!("!! GPU DISPATCH FELL BACK TO THE CPU: site portdev.sumcheck_batch, cause {cause} {detail}");
}

pub(crate) fn refuse(cause: usize) -> Option<()> {
    fell_back(CAUSES[cause], "");
    None
}

/// Fixed refusal prefix when a private profile refuses a host fallback from the port device seam.
pub const SETUP_REFUSED: &str = "ZKML_PORTDEV refused: device batch seam setup failed under private profile";

/// Under `open`, a setup or pre-round failure may fall back to the host; every private profile
/// aborts by name with fixed text (no error detail, no host download of resident operands).
pub fn setup_fallback_ok_at(p: zkml_verifier::profile::Profile) -> Result<(), String> {
    if p == zkml_verifier::profile::Profile::Open {
        return Ok(());
    }
    Err(format!("{SETUP_REFUSED} `{}` (host fallback disabled)", p.name()))
}

/// [`setup_fallback_ok_at`] at the active privacy profile.
pub fn setup_fallback_ok() -> Result<(), String> {
    setup_fallback_ok_at(zkml_reduction::privacy_profile::active())
}

#[cfg(test)]
thread_local! {
    static FLAGS_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `ZKML_PORTDEV` forced to `bits` on this thread (tests only).
#[cfg(test)]
pub(crate) fn with_flags<T>(bits: u32, f: impl FnOnce() -> T) -> T {
    let prev = FLAGS_TEST.with(|c| c.replace(Some(bits)));
    let r = f();
    FLAGS_TEST.with(|c| c.set(prev));
    r
}

fn flags() -> u32 {
    #[cfg(test)]
    if let Some(b) = FLAGS_TEST.with(|c| c.get()) {
        return b;
    }
    static B: OnceLock<u32> = OnceLock::new();
    *B.get_or_init(|| std::env::var("ZKML_PORTDEV").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Fail-closed check for `ZKML_PORTDEV` bit `b` given `raw_flags`, profile `p`, and lift `table`.
/// Under `open`, any requested bit passes. Under any private profile, `ZKML_PORTDEV` must be
/// lifted in `table` AND only bit 1 (`sumcheck_batch`) is admitted; bit 2 (or any other bit) is refused.
pub fn allowed_at(
    b: u32,
    raw_flags: u32,
    p: zkml_verifier::profile::Profile,
    table: &[(&str, &str, &str)],
) -> Result<bool, String> {
    if raw_flags & b == 0 {
        return Ok(false);
    }
    if p == zkml_verifier::profile::Profile::Open {
        return Ok(true);
    }
    crate::v4_route::private_lift_ok_at("ZKML_PORTDEV", p, table)
        .map_err(|why| format!("ZKML_PORTDEV refused: {why}"))?;
    if b != 1 || (raw_flags & !1) != 0 {
        return Err(format!(
            "ZKML_PORTDEV refused: bit mask 0x{raw_flags:x} (bit {b}) is not lifted under `{}` (bit 1 only)",
            p.name()
        ));
    }
    Ok(true)
}

/// True when bit `b` of `ZKML_PORTDEV` is set and admitted at the active profile.
/// Under a private profile, unlifted flags or non-bit-1 masks are refused by name.
pub fn portdev_on(b: u32) -> bool {
    let raw = flags();
    if raw & b == 0 {
        return false;
    }
    if crate::v4_route::open_only().is_ok() {
        return true;
    }
    let p = zkml_reduction::privacy_profile::active();
    match allowed_at(b, raw, p, &crate::v4_route::LIFTED) {
        Ok(v) => v,
        Err(why) => {
            if PROFILE_LINE.swap(1, Ordering::Relaxed) == 0 {
                fell_back("profile", &why);
            } else {
                REFUSED[5].fetch_add(1, Ordering::Relaxed);
            }
            false
        }
    }
}

/// Before the first layer of a proof: counters and cached tables start empty.
pub fn begin() {
    PROFILE_LINE.store(0, Ordering::Relaxed);
    crate::gpu1to1::a6::clear_rope_tables();
    for c in std::iter::once(&SEAM_CALLS).chain(&REFUSED).chain([&ROPE_HITS, &ROPE_MISSES]) {
        c.store(0, Ordering::Relaxed);
    }
}

/// After the last layer of a proof: the cached tables are freed before verify.
pub fn end() {
    crate::gpu1to1::a6::clear_rope_tables();
    if zkml_reduction::wipe::scrub_worker_on() {
        eprintln!("[SCRUBW] scrub jobs {}", zkml_reduction::wipe::jobs());
    }
    if flags() & 7 != 0 {
        let r: Vec<u64> = REFUSED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        eprintln!(
            "[PORTDEV] device batch seam calls {} refused: k3_off {} length {} no_handle {} claimed_sums {} setup {} profile {}; rope cache hits {} misses {}",
            SEAM_CALLS.load(Ordering::Relaxed),
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            ROPE_HITS.load(Ordering::Relaxed),
            ROPE_MISSES.load(Ordering::Relaxed)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_verifier::profile::Profile;

    #[test]
    fn portdev_allowed_at_lifted_bit1_only_and_bit2_refused() {
        let empty: [(&str, &str, &str); 0] = [];
        let incomplete = [("ZKML_PORTDEV", "sha_only", ""), ("ZKML_PORTDEV", "", "sigs_only")];
        let other = [("ZKML_WIT_DEV", "sha", "sigs")];
        let lifted = [("ZKML_PORTDEV", "sha_test", "sigs_row")];

        assert_eq!(allowed_at(1, 0, Profile::Open, &empty), Ok(false));
        assert_eq!(allowed_at(1, 1, Profile::Open, &empty), Ok(true));
        assert_eq!(allowed_at(2, 2, Profile::Open, &empty), Ok(true));
        assert_eq!(allowed_at(1, 3, Profile::Open, &empty), Ok(true));
        assert_eq!(allowed_at(2, 3, Profile::Open, &empty), Ok(true));

        for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            assert_eq!(allowed_at(1, 0, pr, &empty), Ok(false));
            for tbl in [&empty[..], &incomplete[..], &other[..]] {
                for (b, raw) in [(1, 1), (2, 2), (1, 3), (2, 3)] {
                    let err = allowed_at(b, raw, pr, tbl).expect_err("unlifted must refuse");
                    assert!(
                        err.starts_with("ZKML_PORTDEV refused: ")
                            && err.contains("runs only under the `open` privacy profile")
                            && err.contains(pr.name()),
                        "{err}"
                    );
                }
            }
            // Lifted table admits bit 1 alone; bit 2 or any higher bit stays refused fail-closed.
            assert_eq!(allowed_at(1, 1, pr, &lifted), Ok(true));
            assert_eq!(allowed_at(2, 1, pr, &lifted), Ok(false));
            for (b, raw) in [(2, 2), (1, 3), (2, 3), (1, 5)] {
                let err = allowed_at(b, raw, pr, &lifted).expect_err("non-bit-1 must refuse");
                assert!(err.contains("not lifted") && err.contains(pr.name()), "{err}");
            }
        }
    }

    #[test]
    fn portdev_setup_fallback_refuses_all_private_profiles_with_fixed_text() {
        setup_fallback_ok_at(Profile::Open).expect("open allows host fallback");
        for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            let err = setup_fallback_ok_at(pr).expect_err("private must abort");
            assert!(err.starts_with(SETUP_REFUSED) && err.contains(pr.name()) && err.contains("host fallback disabled"), "{err}");
            assert!(!err.contains("Launch") && !err.contains("Alloc") && !err.contains("0x"), "no detail leak: {err}");
        }
        // Source gates: PdErr::Setup checks setup_fallback_ok before host_values_ext;
        // dot_sums_dev keeps part in Class::Secret and never downloads it.
        let gp = include_str!("../gpu_pipeline.rs");
        let arm = &gp[gp.find("Err(crate::gpu1to1::k3::PdErr::Setup(").expect("Setup arm")..];
        let end = arm.find("Err(crate::gpu1to1::k3::PdErr::Run(").expect("Run arm");
        let setup_body = &arm[..end];
        let chk = setup_body.find("portdev::setup_fallback_ok()").expect("setup_fallback_ok in Setup arm");
        let dl = setup_body.find("host_values_ext(").expect("host_values_ext in Setup arm");
        assert!(chk < dl, "private abort must precede host_values_ext");
        let mut_setup = setup_body.replace("portdev::setup_fallback_ok()", "Ok::<(), String>(())");
        assert!(!mut_setup.contains("portdev::setup_fallback_ok()"), "control: missing check caught");

        let k3s = include_str!("k3.rs");
        let ds = &k3s[k3s.find("pub fn dot_sums_dev(").expect("dot_sums_dev")..];
        let ds_end = ds.find("const T_DOT:").expect("T_DOT");
        let ds_body = &ds[..ds_end];
        assert!(ds_body.contains("ScrubBuf::alloc(n_part)"), "part must be Secret ScrubBuf");
        assert!(ds_body.contains("// D2H-SITE portdev_dot_sums"), "D2H-SITE marker required");
        assert!(!ds_body.contains("part.download"), "part must never be downloaded");
        let mut_ds = format!("{ds_body}\nlet _ = part.download_on(Stream::main());");
        assert!(mut_ds.contains("part.download"), "control: part download caught");
    }

    fn upload_ext_vec(v: &[crate::goldilocks::Ext]) -> crate::gpu1to1::k2::DevBuf<u64> {
        use crate::gpu1to1::core::EXT_D;
        use crate::gpu1to1::k2::{Class, DevBuf, Stream};
        use ark_ff::PrimeField;
        let mut words = Vec::with_capacity(EXT_D * v.len());
        for x in v {
            for c in crate::goldilocks::ext_coords(x) {
                words.push(c.into_bigint().0[0]);
            }
        }
        DevBuf::<u64>::upload_on(&words, Class::Work, Stream::main()).expect("upload")
    }

    fn rand_ext(seed: u64, n: usize) -> Vec<crate::goldilocks::Ext> {
        use crate::goldilocks::{ext_from_coords, Ext, Goldilocks};
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            Goldilocks::from(s ^ (s >> 29))
        };
        (0..n).map(|_| ext_from_coords(core::array::from_fn(|_| next()))).collect::<Vec<Ext>>()
    }

    #[test]
    fn portdev_dot_sums_matches_host_and_handles_edge_sizes() {
        use crate::gpu1to1::k3::dot_sums_dev;
        use ark_ff::Zero;
        for (m, len) in [(1usize, 1usize), (1, 17), (3, 256), (4, 4096), (5, 8192)] {
            let fs: Vec<_> = (0..m).map(|h| rand_ext(0x100 + (h as u64) * 31 + len as u64, len)).collect();
            let gs: Vec<_> = (0..m).map(|h| rand_ext(0x900 + (h as u64) * 53 + len as u64, len)).collect();
            let fd: Vec<_> = fs.iter().map(|v| upload_ext_vec(v)).collect();
            let gd: Vec<_> = gs.iter().map(|v| upload_ext_vec(v)).collect();
            let fp: Vec<usize> = fd.iter().map(|b| b.ptr() as usize).collect();
            let gp: Vec<usize> = gd.iter().map(|b| b.ptr() as usize).collect();
            let got = dot_sums_dev(&fp, &gp, len).expect("dot_sums_dev");
            assert_eq!(got.len(), m);
            for h in 0..m {
                let want = fs[h]
                    .iter()
                    .zip(&gs[h])
                    .fold(crate::goldilocks::Ext::zero(), |a, (&x, &y)| a + x * y);
                assert_eq!(got[h], want, "m={m} len={len} h={h}");
            }
        }
        assert!(dot_sums_dev(&[], &[], 16).is_err(), "m=0 refused");
        assert!(dot_sums_dev(&[1], &[1, 2], 16).is_err(), "m mismatch refused");
        assert!(dot_sums_dev(&[1], &[1], 0).is_err(), "len=0 refused");
    }

    #[test]
    fn portdev_dot_sums_d2h_copy_probe_and_leak_control() {
        use crate::gpu1to1::ak3_mem;
        let _iso = ak3_mem::pool_iso::hooks();
        use crate::gpu1to1::core::EXT_D;
        use crate::gpu1to1::k3::dot_sums_dev;

        let (m, len) = (4usize, 8192usize);
        let nb = (len / (256 * 16)).clamp(1, 1024);
        assert!(nb >= 2, "must exercise multi-block partials");
        let fs: Vec<_> = (0..m).map(|h| rand_ext(0xA000 + h as u64, len)).collect();
        let gs: Vec<_> = (0..m).map(|h| rand_ext(0xB000 + h as u64, len)).collect();
        let fd: Vec<_> = fs.iter().map(|v| upload_ext_vec(v)).collect();
        let gd: Vec<_> = gs.iter().map(|v| upload_ext_vec(v)).collect();
        let fp: Vec<usize> = fd.iter().map(|b| b.ptr() as usize).collect();
        let gp: Vec<usize> = gd.iter().map(|b| b.ptr() as usize).collect();

        let sec0 = ak3_mem::secret_d2h_count();
        let (c0, b0) = ak3_mem::all_d2h_count();
        let _sums = dot_sums_dev(&fp, &gp, len).expect("dot_sums_dev");
        let sec1 = ak3_mem::secret_d2h_count();
        let (c1, b1) = ak3_mem::all_d2h_count();

        let want_bytes = (8 * EXT_D * m) as u64;
        assert_eq!(sec1 - sec0, 0, "0 Secret D2H in dot_sums_dev");
        assert_eq!((c1 - c0, b1 - b0), (1, want_bytes), "only the m public final sums may cross D2H");
        let sites = ak3_mem::d2h_sites();
        assert!(
            sites.keys().any(|(f, _, sz)| f.ends_with("src/gpu1to1/k3.rs") && *sz == want_bytes),
            "expected k3.rs D2H site of {want_bytes} B: {sites:?}"
        );

        // Planted leak control: simulating old combined work download (m * nb + m) + Secret D2H trips probe.
        let leak_bytes = 8 * EXT_D * (m * nb + m);
        ak3_mem::note_d2h(leak_bytes);
        ak3_mem::note_secret_d2h();
        let (c2, b2) = ak3_mem::all_d2h_count();
        assert_eq!(ak3_mem::secret_d2h_count() - sec1, 1, "control: secret D2H tripped");
        assert!(c2 - c1 == 1 && b2 - b1 > want_bytes, "control: partial-sum D2H byte count tripped");
    }

    #[test]
    fn portdev_dot_sums_scrubs_secret_part_with_canary() {
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        use crate::gpu1to1::core::EXT_D;
        use crate::gpu1to1::k2_test_hooks;
        use crate::gpu1to1::k3::dot_sums_dev;

        let (m, len) = (3usize, 8192usize);
        let nb = (len / (256 * 16)).clamp(1, 1024);
        let want_part_bytes = (8 * EXT_D * m * nb) as u64;
        let fs: Vec<_> = (0..m).map(|h| rand_ext(0xC100 + h as u64, len)).collect();
        let gs: Vec<_> = (0..m).map(|h| rand_ext(0xD100 + h as u64, len)).collect();
        let fd: Vec<_> = fs.iter().map(|v| upload_ext_vec(v)).collect();
        let gd: Vec<_> = gs.iter().map(|v| upload_ext_vec(v)).collect();
        let fp: Vec<usize> = fd.iter().map(|b| b.ptr() as usize).collect();
        let gp: Vec<usize> = gd.iter().map(|b| b.ptr() as usize).collect();

        k2_test_hooks::start(false);
        let _ = dot_sums_dev(&fp, &gp, len).expect("dot_sums_dev");
        let (blocks, bytes, nz) = k2_test_hooks::stop();
        assert_eq!((blocks, bytes, nz), (1, want_part_bytes, 0), "part must scrub to zero before free");

        // Positive control: skipping zeroing must observe nonzero secret partials in part.
        k2_test_hooks::start(true);
        let _ = dot_sums_dev(&fp, &gp, len).expect("dot_sums_dev canary");
        let (cblocks, cbytes, cnz) = k2_test_hooks::stop();
        assert_eq!((cblocks, cbytes, cnz), (1, want_part_bytes, 1), "canary: unscrubbed part must be nonzero");
    }

    #[test]
    fn portdev_dot_sums_tsc1_two_secret_launch_log_equal() {
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        use crate::gpu1to1::ak3;
        use crate::gpu1to1::k3::dot_sums_dev;

        let run = |m: usize, len: usize, seed: u64| {
            let fs: Vec<_> = (0..m).map(|h| rand_ext(seed + h as u64, len)).collect();
            let gs: Vec<_> = (0..m).map(|h| rand_ext(seed + 1000 + h as u64, len)).collect();
            let fd: Vec<_> = fs.iter().map(|v| upload_ext_vec(v)).collect();
            let gd: Vec<_> = gs.iter().map(|v| upload_ext_vec(v)).collect();
            let fp: Vec<usize> = fd.iter().map(|b| b.ptr() as usize).collect();
            let gp: Vec<usize> = gd.iter().map(|b| b.ptr() as usize).collect();
            ak3::launch_log_start();
            let _ = dot_sums_dev(&fp, &gp, len).expect("dot_sums_dev");
            ak3::launch_log_take()
        };

        let log_a = run(4, 8192, 0x1111);
        let log_b = run(4, 8192, 0x9999);
        let ids: Vec<u32> = log_a.iter().map(|e| e[0]).collect();
        assert_eq!(ids, vec![43, 44], "expected K_PDEV_DOT_PART (43) and K_PDEV_DOT_FIN (44)");
        assert_eq!(log_a, log_b, "T-SC1 launch logs must match across 2 secret inputs");

        // Control: different public m changes the launch log.
        let log_ctl = run(3, 8192, 0x1111);
        assert_ne!(log_a, log_ctl, "control: different shape must diverge");
    }
}
