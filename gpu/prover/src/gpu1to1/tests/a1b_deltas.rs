#![cfg(test)]
//! A1b deltas: device tests, `cuda_kernels` test builds.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case: device == model == pin (A1b off); a refused case gives `None` on
//! the device and a panic in the pin. Cases: `model::a1b_deltas::cases`.
//! `rho_mirror`: the `rho` entry H36 publishes is the bytes H16 reads, once.

/// The case families: `model::a1b_deltas::cases` and `edges::a1b_deltas`.
const CASES: &[&str] = &["deltas_class6", "l15_edges"];

#[cfg(feature = "cuda_kernels")]
mod run {
    use crate::gpu1to1::a1b_deltas as tw;
    use crate::gpu1to1::core::B;
    use crate::gpu1to1::flags::{self, Wp};
    use crate::committed_wide_exp::{build_witness, CommittedWideExpOverride, WexpWitness};
    use crate::gpu1to1::a1a;
    use crate::gpu1to1::k2::{self, Class, DevBuf};
    use std::sync::atomic::Ordering::Relaxed;
    use crate::gpu1to1::mirror;
    use crate::gpu1to1::model::a1a::fixtures::{assert_same_witness, params, tab_small, xs, SMALL};
    use crate::gpu1to1::model::a1b_deltas::{cases::*, deltas_model};

    fn silent<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
        let h = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        std::panic::set_hook(h);
        r
    }

    pub fn pin(cs: &Case) -> Option<(Vec<B>, Vec<i64>)> {
        silent(|| {
            let mut out = None;
            flags::with(Wp::A1b, false, || {
                out = Some(crate::stark::wide_exp_ext::block_witness(&cs.scaled, cs.nrv, cs.ncv, cs.mask, &cs.cfg))
            });
            out
        })
        .ok()
        .flatten()
    }

    /// Model cases and `edges::a1b_deltas`: `(answered, refused)`.
    pub fn edges(big: bool, fail_at: u32) -> (usize, usize) {
        let (a, b) = edges_of(deltas_cases(big), fail_at);
        let (c, d) = edges_of(l15_cases(big), fail_at);
        (a + c, b + d)
    }

    /// `(model, edges)` counts of `(answered, refused)` at `fail_at = 0`.
    pub fn split(big: bool) -> ((usize, usize), (usize, usize)) {
        (edges_of(deltas_cases(big), 0), edges_of(l15_cases(big), 0))
    }

    /// `(answered, refused)`; panics on any disagreement.
    pub fn edges_of(cases: Vec<Case>, fail_at: u32) -> (usize, usize) {
        let (mut ok, mut refused) = (0, 0);
        for cs in cases {
            let want = pin(&cs);
            let model = deltas_model(&cs.scaled, cs.nrv, cs.ncv, cs.mask, &cs.cfg);
            assert_eq!(model.is_ok(), want.is_some(), "{}: model vs pin", cs.name);
            tw::fault::FAIL_AT.with(|c| c.set(fail_at));
            let got = tw::hook_block_witness(&cs.scaled, cs.nrv, cs.ncv, cs.mask, &cs.cfg);
            tw::fault::FAIL_AT.with(|c| c.set(0));
            match (got, want) {
                (Some(g), Some(w)) => {
                    assert_eq!(g, w, "{}: device vs pin", cs.name);
                    ok += 1;
                }
                (None, None) => refused += 1,
                (None, Some(_)) if fail_at > 0 => {}
                (g, w) => panic!("{} fail_at={fail_at}: device some={} pin some={}", cs.name, g.is_some(), w.is_some()),
            }
        }
        (ok, refused)
    }

    fn dev_i64(v: &crate::gpu1to1::mirror::DevView<i64>) -> Vec<i64> {
        let mut b = vec![0u8; v.len() * 8];
        crate::gpu1to1::k2::d2h_bytes(&mut b, v.ptr() as *const std::ffi::c_void, "rho mirror").expect("d2h");
        b.chunks(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect()
    }

    fn same_witness(a: &WexpWitness, b: &WexpWitness) -> bool {
        a.cols == b.cols && a.mm == b.mm && a.sm == b.sm && a.denom == b.denom
    }

    /// An honest unmasked block at `SMALL` (A1a's tabulable config).
    fn small_block(seed: u64, nrv: usize, ncv: usize) -> Vec<B> {
        let mut r = xs(seed);
        let fx = |m: i64| crate::wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), SMALL.frac_bits);
        (0..(1usize << (nrv + ncv))).map(|_| fx((r() % 1024) as i64 - 512)).collect()
    }

    /// The `rho` mirror entry, H36 to H16: `[chained, hits, absent, faulted]`.
    pub fn rho_mirror() -> [usize; 4] {
        // A shared GPU can have under 8 GiB free: K2's reserve would refuse.
        k2::TEST_RESERVE.store(1, Relaxed);
        let n = flags_k2_scope(rho_mirror_cases);
        k2::TEST_RESERVE.store(0, Relaxed);
        n
    }

    fn flags_k2_scope(f: impl FnOnce() -> [usize; 4]) -> [usize; 4] {
        let mut out = [0usize; 4];
        flags::with(Wp::K2, true, || {
            let s = mirror::scope("a1b-deltas-gk");
            out = f();
            drop(s);
        });
        out
    }

    fn rho_mirror_cases() -> [usize; 4] {
        use crate::gpu1to1::a1a::{Fault, FAULT};
        let mut n = [0usize; 4];
        let tab = tab_small();
        for (i, &(nrv, ncv)) in [(1usize, 1usize), (2, 3), (4, 4), (3, 6), (6, 5)].iter().enumerate() {
            let scaled = small_block(0x5eed + i as u64, nrv, ncv);
            let p = params(SMALL, 0, nrv, ncv, None);
            let h36 = || tw::hook_block_witness(&scaled, nrv, ncv, None, &SMALL).expect("an honest block");
            flags::with(Wp::K2, true, || {
                // No publish without its consumer (A1a off, or the reveal arm).
                flags::with(Wp::A1a, false, || {
                    let _cw = CommittedWideExpOverride::on(true);
                    let (_, rho) = h36();
                    assert!(mirror::lookup(&rho).is_none(), "rho published with A1a off");
                    n[2] += 1;
                });
                flags::with(Wp::A1a, true, || {
                    {
                        let _cw = CommittedWideExpOverride::on(false);
                        let (_, rho) = h36();
                        assert!(mirror::lookup(&rho).is_none(), "rho published in the reveal arm");
                        n[2] += 1;
                    }
                    let _cw = CommittedWideExpOverride::on(true);
                    let (s_max, rho) = h36();
                    let v = mirror::lookup(&rho).expect("rho published");
                    assert!(v.len() == rho.len() && dev_i64(&v) == rho, "rho mirror bytes");
                    drop(v);
                    let host = build_witness(&p, tab, &s_max, &rho).expect("host witness");
                    let dev = a1a::hook_build_witness(&p, tab, &s_max, &rho).expect("H16");
                    assert_same_witness(&dev, &host, "rho chain");
                    assert!(mirror::lookup(&rho).is_none(), "H16 left the rho entry");
                    n[0] += 1;
                    // A wrong device copy under rho's key: H16 reads the entry.
                    let mut bad = rho.clone();
                    bad[0] ^= 1;
                    mirror::publish(&rho, DevBuf::upload(&bad, Class::Work).expect("upload"));
                    let got = a1a::hook_build_witness(&p, tab, &s_max, &rho);
                    let moved = got.as_ref().map_or(true, |w| !same_witness(w, &host));
                    // Gate mode drops a stale entry and uploads the host copy.
                    assert_eq!(moved, !flags::gate_mode(), "H16 did not read the rho entry");
                    assert!(mirror::lookup(&rho).is_none(), "H16 left the wrong entry");
                    n[1] += 1;
                    // A failed H16 with the entry present: None, no CUDA error, entry gone.
                    for f in [Fault::Upload, Fault::Inv, Fault::Launch] {
                        let (s_max, rho) = h36();
                        assert!(mirror::lookup(&rho).is_some(), "{f:?}: rho not published");
                        FAULT.with(|x| x.set(Some(f)));
                        let got = a1a::hook_build_witness(&p, tab, &s_max, &rho);
                        FAULT.with(|x| x.set(None));
                        assert!(got.is_none(), "{f:?}: a faulted H16 answered");
                        assert_eq!(crate::gpu1to1::a1a_ffi::clear_error(), 0, "{f:?}: CUDA error pending");
                        assert!(mirror::lookup(&rho).is_none(), "{f:?}: a failed H16 left the rho entry");
                        n[3] += 1;
                    }
                });
            });
        }
        n
    }

    pub fn counts() -> (u64, u64) {
        crate::gpu_dispatch::snapshot()
            .into_iter()
            .find(|(k, _)| *k == "sub.1to1.a1b.deltas")
            .map_or((0, 0), |(_, c)| (c.device, c.launch_failed))
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_deltas_gk_edges() {
    assert!(!CASES.is_empty(), "a1b_deltas: no G-K edge cases yet (day-0 stub)");
    let ((ok, refused), (l15_ok, l15_ref)) = run::split(true);
    eprintln!("[A1B-DELTAS-GK] edges ok={ok} refused={refused} l15_ok={l15_ok} l15_refused={l15_ref}");
    assert!(ok > 0 && refused > 0 && l15_ok > 0 && l15_ref > 0);
    let [chained, hits, absent, faulted] = run::rho_mirror();
    eprintln!("[A1B-DELTAS-GK] rho_mirror chained={chained} hits={hits} absent={absent} faulted={faulted}");
    assert!(chained > 0 && hits == chained && absent == 2 * chained && faulted == 3 * chained);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_deltas_gk_fallback() {
    assert!(!CASES.is_empty(), "a1b_deltas: no G-K fallback cases yet (day-0 stub)");
    for k in 1..=3u32 {
        let before = run::counts();
        let (ok, _) = run::edges(false, k);
        let after = run::counts();
        assert_eq!(ok, 0, "fail_at={k}: a forced DevErr still answered");
        assert!(after.1 > before.1, "fail_at={k}: no launch_failed recorded");
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_deltas_census_fires() {
    assert!(!CASES.is_empty(), "a1b_deltas: no census case yet (day-0 stub)");
    let before = run::counts();
    let _ = run::edges(false, 0);
    let after = run::counts();
    assert!(after.0 > before.0, "device count did not grow");
    assert_eq!(after.1, before.1, "a clean run recorded launch_failed");
}
