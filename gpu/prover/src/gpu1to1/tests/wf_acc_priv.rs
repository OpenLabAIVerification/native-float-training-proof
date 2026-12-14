#![cfg(test)]
//! L7a: the private head sum (`wf.acc` under hiding, flag `ZKML_WF_ACC_PRIV`). DEV, not of record.
//!
//! The device add reads 2 device-resident operands at public positions and writes a `Class::Secret`
//! sum; nothing crosses to the host; every failure aborts by name. Each check has a control.

use crate::gpu1to1::core::B;
use crate::gpu1to1::wf::{self, AccArm};
use crate::gpu_ntt::GpuMatrix;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

fn rand_vec(r: &mut Lcg, n: usize) -> Vec<u64> {
    (0..n).map(|_| r.next() % crate::spec_gl::P).collect()
}

fn dev(p: &mut GpuPipeline, v: &[u64]) -> DeviceResident<B> {
    p.adopt_device(GpuMatrix::register(v).expect("register"), Vec::new(), true)
}

fn host_add(a: &[u64], b: &[u64]) -> Vec<u64> {
    a.iter().zip(b).map(|(&x, &y)| ((x as u128 + y as u128) % crate::spec_gl::P as u128) as u64).collect()
}

/// No value of the data in a fixed text: the tags `1TO1` and `1to1` (the site name) aside, no digit.
fn no_data(t: &str) -> bool {
    !t.replace("1TO1", "").replace("1to1", "").chars().any(|c| c.is_ascii_digit())
}

/// The text of the abort that `f` raises (the panic message is fixed; the site text goes to `LAST_ABORT`).
fn abort_text(f: impl FnOnce()) -> String {
    wf::LAST_ABORT.with(|a| a.borrow_mut().clear());
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    assert!(r.is_err(), "the call must abort");
    wf::LAST_ABORT.with(|a| a.borrow().clone())
}

/// The arm is a function of public values only: the open profile is unchanged, hiding without the flag
/// stays on the pin path, hiding with the flag lifts `wf.acc` alone, and each missing precondition is a
/// refusal by name with a fixed text.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_priv_arm_table() {
    // (wf_on, hiding, flag, head_dom, timing, lazy)
    assert_eq!(wf::acc_arm_of(true, false, false, true, false, true), Ok(AccArm::Open));
    assert_eq!(wf::acc_arm_of(false, false, true, true, false, true), Ok(AccArm::Off), "open profile ignores the flag");
    assert_eq!(wf::acc_arm_of(false, true, false, true, false, true), Ok(AccArm::Off), "hiding without the flag");
    assert_eq!(wf::acc_arm_of(false, true, true, true, false, true), Ok(AccArm::Private));
    let mut n = 0;
    for (hd, tm, lz, why) in [
        (false, false, true, "head-domain"),
        (true, true, true, "timing"),
        (true, false, false, "lazy mirror"),
    ] {
        let e = wf::acc_arm_of(false, true, true, hd, tm, lz).expect_err("a missing precondition refuses");
        assert!(e.starts_with("[1TO1-REFUSED] wf.acc under the private profile") && e.contains(why), "{e}");
        assert!(no_data(&e), "no value in the text: {e}");
        n += 1;
    }
    assert_eq!(n, 3, "count of preconditions checked");
}

/// The sum of 3 heads and the residual add equal the host field sums; no host copy is made on the lifted
/// path (the transfer ledger does not move; control: a host read does move it); the sums are
/// `Class::Secret` (the freed block reads zero).
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_priv_sum_equals_host_secret_no_copy() {
    use crate::gpu_ntt::SCRUB_READBACK;
    let n = 8192usize;
    let mut r = Lcg(41);
    let (h0, h1, h2, xv) = (rand_vec(&mut r, n), rand_vec(&mut r, n), rand_vec(&mut r, n), rand_vec(&mut r, n));
    let mut p = GpuPipeline::new();
    let (d0, d1, d2, dx) = (dev(&mut p, &h0), dev(&mut p, &h1), dev(&mut p, &h2), dev(&mut p, &xv));
    let led0 = p.ledger();
    let a01 = wf::acc_private(&mut p, &d0, &d1);
    let a012 = wf::acc_private(&mut p, &a01, &d2);
    let x2 = wf::acc_private(&mut p, &dx, &a012);
    let led1 = p.ledger();
    assert_eq!((led1.h2d_calls, led1.d2h_calls), (led0.h2d_calls, led0.d2h_calls), "a host copy on the lifted path");
    let got = crate::backend::conv_to_u64(&p.materialize(&x2));
    let led2 = p.ledger();
    assert!(led2.d2h_calls > led1.d2h_calls, "control: a host read must move the ledger");
    let want = host_add(&xv, &host_add(&host_add(&h0, &h1), &h2));
    assert_eq!(got, want, "device sum differs from the host field sum");
    for (name, v) in [("x2", x2), ("a012", a012), ("a01", a01)] {
        SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
        drop(v);
        let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).unwrap_or_else(|| panic!("{name}: scrub hook did not run"));
        assert!(back.len() == n && back.iter().all(|&w| w == 0), "{name}: freed block not zero (not Class::Secret)");
    }
    eprintln!("[WF-ACC-PRIV] PASS n={n}");
}

/// T-SC1 at the call level: the launch log of the lifted path (kernel, n, grid) is equal over 3 data sets
/// of 1 shape and is not empty; the control (a longer buffer) changes it.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_priv_launch_log_equal_over_data() {
    let run = |seed: u64, n: usize| {
        wf::ACC_LAUNCHES.with(|l| l.borrow_mut().clear());
        let mut r = Lcg(seed);
        let mut p = GpuPipeline::new();
        let (a, b, c) = (rand_vec(&mut r, n), rand_vec(&mut r, n), rand_vec(&mut r, n));
        let (da, db, dc) = (dev(&mut p, &a), dev(&mut p, &b), dev(&mut p, &c));
        let s = wf::acc_private(&mut p, &da, &db);
        let _ = wf::acc_private(&mut p, &s, &dc);
        wf::ACC_LAUNCHES.with(|l| l.borrow().clone())
    };
    let logs: Vec<_> = [1u64, 2, 3].iter().map(|&s| run(s, 4096)).collect();
    assert!(logs[0].len() == 2, "launch log empty or short: {:?}", logs[0]);
    assert!(logs.iter().all(|l| *l == logs[0]), "T-SC1: the launch log depends on the data: {logs:?}");
    assert_ne!(run(1, 8192), logs[0], "control: a longer buffer must change the launch log");
}

/// Every failure aborts by name before any launch, with a fixed text and no value of the data. Controls:
/// the launch log stays empty, and the texts differ by site.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_priv_aborts_by_name() {
    let mut p = GpuPipeline::new();
    let mut r = Lcg(7);
    let a = dev(&mut p, &rand_vec(&mut r, 64));
    let b = dev(&mut p, &rand_vec(&mut r, 128));
    // A DeviceResident is always device-backed on a GPU build, so the operand check is tested on its own function.
    wf::ACC_LAUNCHES.with(|l| l.borrow_mut().clear());
    let t_host = abort_text(|| {
        let _ = wf::require_resident(None);
    });
    assert!(crate::gpu1to1::mirror::from_resident(&a).is_some(), "control: a resident operand passes");
    let t_shape = abort_text(|| {
        let _ = wf::acc_private(&mut p, &a, &b);
    });
    let t_sum = abort_text(|| wf::private_host_sum_abort("hst.requant_sum"));
    assert!(t_host.contains("not device-resident"), "{t_host}");
    assert!(t_shape.contains("shape"), "{t_shape}");
    assert_eq!(t_sum, "[1TO1-ABORT-PRIVATE] hst.requant_sum: the head sum of Secret data stays on the device");
    for t in [&t_host, &t_shape, &t_sum] {
        assert!(t.starts_with("[1TO1-ABORT-PRIVATE]") && no_data(t), "{t}");
    }
    assert!(t_host != t_shape && t_shape != t_sum, "texts must differ by site");
    assert!(wf::ACC_LAUNCHES.with(|l| l.borrow().is_empty()), "an abort must come before any launch");
}

/// The forward calls the private entry and the aborts at every host arm, the host scan of the sum is gone,
/// the hedge stays refused, and the entry itself has no host copy. Control: the scan reports a planted copy.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_priv_sites_wired() {
    let fi = include_str!("../../resident/model/faithful_inference.rs");
    let mlp = include_str!("../../resident/mlp/sound.rs");
    let wfs = include_str!("../wf.rs");
    for needle in [
        "crate::gpu1to1::wf::acc_private(p, &a, &attn_h_dev)",
        "crate::gpu1to1::wf::acc_private(p, x_dev, a)",
        "private_host_sum_abort(\"hst.requant_sum\")",
        "private_host_sum_abort(\"wf.acc flush\")",
        "private_host_sum_abort(\"wf.acc final\")",
        "private_host_sum_abort(\"fwd.attn.resid\")",
        "host_heads == 0",
    ] {
        assert!(fi.contains(needle), "the forward lost: {needle}");
    }
    assert!(!fi.contains("all(|v| v.is_zero())"), "the host scan of the Secret sum is back");
    assert!(mlp.contains("gpu1to1_hook!(Wf, \"wf.hedge\""), "the hedge must stay behind the Wf flag (refused under hiding)");
    let body = |src: &str| {
        let i = src.find("pub(crate) fn acc_private").expect("acc_private");
        let rest = &src[i..];
        rest[..rest.find("\n}\n").expect("end of acc_private")].to_string()
    };
    let has_copy = |b: &str| ["materialize", "download", "upload", "host_view", "to_vec()"].iter().any(|w| b.contains(w));
    assert!(!has_copy(&body(wfs)), "acc_private makes a host copy");
    assert!(!body(wfs).contains("input_view") && body(wfs).contains("require_resident(from_resident("), "acc_private takes an operand by upload");
    assert!(body(wfs).contains("TwinProbe::new_private(\"sub.1to1.wf.acc\")"), "acc_private must use the private probe");
    assert!(!body(wfs).contains("TwinProbe::new(\"sub.1to1.wf.acc\")"), "acc_private must not use the open probe");
    let planted = body(wfs).replace("drop((av, xv));", "let _h = p.materialize(&x_);");
    assert!(has_copy(&planted), "control: a planted copy must be seen");
    assert!(body(wfs).replace("require_resident(from_resident(acc))", "input_view(p, acc)").contains("input_view"), "control: a planted upload must be seen");
    assert!(!body(wfs).replace("TwinProbe::new_private(", "TwinProbe::new(").contains("TwinProbe::new_private("), "control: an open probe swap must be seen");
}

/// Injected Launch fault in `wf::acc_private` (gk_test only): aborts by name and
/// emits the fixed private `TwinProbe::new_private` failure line (no `err=`).
/// Control: an open `TwinProbe::new` line carries `err=`.
#[cfg(all(feature = "cuda_kernels", feature = "gk_test"))]
#[test]
fn wf_acc_priv_fault_logs_fixed_private_probe_line() {
    use crate::gpu1to1::a8;
    use crate::gpu1to1::core::{DevErr, TwinProbe, LAST_FAILURE_LINE};
    let mut p = GpuPipeline::new();
    let mut r = Lcg(99);
    let a = dev(&mut p, &rand_vec(&mut r, 64));
    let b = dev(&mut p, &rand_vec(&mut r, 64));
    LAST_FAILURE_LINE.with(|c| *c.borrow_mut() = None);
    a8::fault::set(Some(a8::Stage::Launch));
    let txt = abort_text(|| {
        let _ = wf::acc_private(&mut p, &a, &b);
    });
    a8::fault::set(None);
    let _ = crate::gpu1to1::a8_ffi::clear_error();
    assert_eq!(txt, "[1TO1-ABORT-PRIVATE] sub.1to1.wf.acc: the device add failed");
    let line = LAST_FAILURE_LINE.with(|c| c.borrow().clone()).expect("private probe line");
    assert_eq!(line, "[1TO1-FALLBACK] site=sub.1to1.wf.acc private profile: the error is not printed");
    assert!(!line.contains("err="), "private probe line leaked error: {line}");
    // Control: the open probe carries `err=`.
    let mut open_pr = TwinProbe::new("sub.1to1.wf.acc");
    assert!(open_pr.try_dev::<()>(|| Err(DevErr::Cuda { rc: 700, at: "a8: add" })).is_none());
    drop(open_pr);
    let open_line = LAST_FAILURE_LINE.with(|c| c.borrow().clone()).expect("open probe line");
    assert!(open_line.contains("err="), "control: open probe must carry err=: {open_line}");
}
