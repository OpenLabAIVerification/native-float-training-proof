#![cfg(test)]
//! Second-author device tests of PRIVFIX1 (S1 to S5, S12, S13). Deepak Buddha.
//! From the spec only. They need a GPU slot; the margins test needs none.
//! Not covered: the device-fault scrub of S4 (no probe of the k2 frees).

use crate::gpu1to1::a8::residual_twin_c;
use crate::gpu1to1::core::B;
use crate::gpu1to1::k2::Class;
use crate::gpu_pipeline::{GpuPipeline, WeightSite, MIRROR_SCRUB_READBACK};
use std::process::Command;
use zkml_reduction::privacy_profile::ProfileOverride;
use zkml_verifier::profile::Profile;

const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];
const P_GL: u64 = 0xFFFF_FFFF_0000_0001;
const MODE: &str = "PF1SA_DEV_MODE";

fn canon(n: usize, seed: u64) -> Vec<u64> {
    (0..n as u64)
        .map(|i| match i % 7 {
            0 => P_GL - 1,
            1 => 0,
            2 => P_GL - 2 - (i % 11),
            _ => 1 + i.wrapping_mul(0x9E37_79B9).wrapping_add(seed) % (P_GL - 1),
        })
        .collect()
}

fn field(u: &[u64]) -> Vec<B> {
    u.iter().map(|&x| B::from(x)).collect()
}

fn sum_mod(a: &[u64], b: &[u64]) -> Vec<u64> {
    a.iter().zip(b).map(|(&x, &y)| ((x as u128 + y as u128) % P_GL as u128) as u64).collect()
}

fn mirror_hook_clear() {
    MIRROR_SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
}

fn mirror_hook() -> Option<Vec<u8>> {
    MIRROR_SCRUB_READBACK.with(|c| c.borrow().clone())
}

fn counter_on() -> bool {
    cfg!(debug_assertions)
}

fn scrubs_seen() -> u64 {
    zkml_reduction::wipe::readback().0
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s2_the_residual_twin_adds_in_the_field_in_both_classes() {
    for cls in [Class::Work, Class::Secret] {
        for n in [1usize, 37, 4096, 70_001] {
            let (xs, at) = (canon(n, 1), canon(n, 2));
            let want = sum_mod(&xs, &at);
            let mut p = GpuPipeline::new();
            let x = p.upload_base(&field(&xs));
            let d = residual_twin_c(&mut p, &x, &field(&at), cls).expect("SA_FAIL s2: the twin answered Err");
            assert_eq!(crate::backend::conv_to_u64(d.host_view()), want, "SA_FAIL s2: mirror words (n {n})");
            let h = d.device_handle().expect("SA_FAIL s2: no device handle");
            assert_eq!(h.download_u64().expect("download"), want, "SA_FAIL s2: device words (n {n})");
            assert_eq!(h.is_secret(), cls == Class::Secret, "SA_FAIL s1: the class of the output (n {n})");
        }
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s3_the_secret_sum_mirror_is_zeroed_before_its_free_and_the_work_one_is_not() {
    let n = 513usize;
    let (xs, at) = (canon(n, 3), canon(n, 4));
    for cls in [Class::Secret, Class::Work] {
        let mut p = GpuPipeline::new();
        let x = p.upload_base(&field(&xs));
        let d = residual_twin_c(&mut p, &x, &field(&at), cls).expect("twin");
        mirror_hook_clear();
        drop(d);
        match (cls, mirror_hook()) {
            (Class::Secret, Some(b)) => {
                assert_eq!(b.len(), 8 * n, "SA_FAIL s3: bytes read back");
                assert!(b.iter().all(|&v| v == 0), "SA_FAIL s3: the Secret mirror was not zeroed at its free");
            }
            (Class::Secret, None) => panic!("SA_FAIL s3: no scrub of the Secret mirror"),
            (_, h) => assert!(h.is_none(), "SA_FAIL s3: control: the Work mirror was wiped"),
        }
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s4_a_length_mismatch_has_one_fixed_text_with_no_data() {
    for cls in [Class::Work, Class::Secret] {
        let mut p = GpuPipeline::new();
        let (xs, a1, a2) = (canon(64, 5), canon(63, 6), canon(63, 7));
        let x = p.upload_base(&field(&xs));
        let e1 = residual_twin_c(&mut p, &x, &field(&a1), cls).err().expect("SA_FAIL s4: a short input was accepted");
        let e2 = residual_twin_c(&mut p, &x, &field(&a2), cls).err().expect("SA_FAIL s4: a short input was accepted");
        let (t1, t2) = (format!("{e1:?}"), format!("{e2:?}"));
        assert_eq!(t1, t2, "SA_FAIL s4: the text depends on the data");
        for v in a1.iter().chain(&xs).filter(|&&v| v > 99_999) {
            assert!(!t1.contains(&v.to_string()), "SA_FAIL s4: the text holds a data value");
        }
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s12_the_adopt_under_hiding_is_a_secret_handle_with_a_moved_host_buffer() {
    for pr in PRIVATE {
        let _g = ProfileOverride::on(pr);
        let mut p = GpuPipeline::new();
        let out = field(&canon(777, 8));
        let (ptr, want) = (out.as_ptr(), out.clone());
        let d = p.adopt_resident_base(out);
        assert_eq!(d.host_view().as_ptr(), ptr, "SA_FAIL s12: the adopt copied the host buffer ({})", pr.name());
        assert!(d.host_view() == &want[..]);
        let h = d.device_handle().expect("SA_FAIL s12: no device handle");
        assert!(h.is_secret(), "SA_FAIL s12: the adopted handle is not secret under {}", pr.name());
        mirror_hook_clear();
        drop(d);
        let b = mirror_hook().expect("SA_FAIL s12: the mirror was not scrubbed at the free");
        assert!(b.len() == 8 * 777 && b.iter().all(|&v| v == 0), "SA_FAIL s12: the mirror was not zero at its free");
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s12_the_open_adopt_is_not_a_secret_handle() {
    let _g = ProfileOverride::on(Profile::Open);
    let mut p = GpuPipeline::new();
    let d = p.adopt_resident_base(field(&canon(300, 9)));
    let h = d.device_handle().expect("handle");
    assert!(!h.is_secret(), "SA_FAIL s12: control: the open adopt is secret");
}

/// The scrubs an upload makes of its raw u64 copy, under a profile.
fn upload_scrubs(pr: Profile) -> [u64; 4] {
    let _g = ProfileOverride::on(pr);
    let mut p = GpuPipeline::new();
    let host = field(&canon(2048, 10));
    let mut out = [0u64; 4];
    let b = scrubs_seen();
    drop(p.upload_base(&host));
    out[0] = scrubs_seen() - b;
    let b = scrubs_seen();
    drop(p.upload_base_owned(host.clone()));
    out[1] = scrubs_seen() - b;
    let b = scrubs_seen();
    let w = p.upload_weight(WeightSite::Unembed { s: 3 }, || host.clone());
    out[2] = scrubs_seen() - b;
    drop(w);
    let b = scrubs_seen();
    drop(p.adopt_resident_base(host.clone()));
    out[3] = scrubs_seen() - b;
    out
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s13_every_upload_path_scrubs_its_raw_copy_under_hiding_and_none_when_open() {
    if !counter_on() {
        println!("SA_NOTE s13: the scrub count is read in the debug form only");
        return;
    }
    for pr in PRIVATE {
        let c = upload_scrubs(pr);
        for (i, n) in c.iter().enumerate() {
            assert!(*n >= 1, "SA_FAIL s13: upload path {i} made no scrub of its raw copy under {}", pr.name());
        }
    }
    let open = upload_scrubs(Profile::Open);
    assert_eq!(open[0..3], [0, 0, 0], "SA_FAIL s13: the open profile scrubbed on an upload path: {open:?}");
}

fn read_margins() -> String {
    match std::panic::catch_unwind(crate::gpu1to1::fwd5::margins_on) {
        Ok(b) => format!("margins value {b}"),
        Err(e) => {
            let t = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            format!("margins refused {}", t.unwrap_or_default())
        }
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_dev_child_probe() {
    if std::env::var(MODE).is_ok() {
        println!("PF1SA {}", read_margins());
    }
}

fn run_child(env: &[(&str, &str)]) -> Vec<String> {
    let name = format!("{}::sa_dev_child_probe", module_path!().split_once("::").expect("crate prefix").1);
    let mut c = Command::new(std::env::current_exe().expect("exe"));
    c.args(["--exact", &name, "--nocapture", "--test-threads=1"]).env(MODE, "1");
    for k in ["ZKML_PRIVACY_PROFILE", "ZKML_FWD5_MARGINS", "ZKML_HIDE"] {
        c.env_remove(k);
    }
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("child spawn");
    let so = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success() && so.contains("1 passed"), "SA_FAIL child failed:\n{so}");
    so.lines().filter_map(|l| l.find("PF1SA ").map(|i| l[i + 6..].to_string())).collect()
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn sa_s5_the_margins_flag_refuses_by_name_under_each_private_profile() {
    for pr in PRIVATE {
        let l = run_child(&[("ZKML_FWD5_MARGINS", "1"), ("ZKML_PRIVACY_PROFILE", pr.name())]);
        assert_eq!(l.len(), 1, "{l:?}");
        assert!(l[0].starts_with("margins refused "), "SA_FAIL s5: not refused under {}: {}", pr.name(), l[0]);
        assert!(l[0].contains("ZKML_FWD5_MARGINS") && l[0].contains(pr.name()), "SA_FAIL s5: text: {}", l[0]);
        let digits: String = l[0].replace("ZKML_FWD5_MARGINS", "").chars().filter(char::is_ascii_digit).collect();
        assert!(digits.is_empty(), "SA_FAIL s5: the text holds a number: {}", l[0]);
        let l = run_child(&[("ZKML_PRIVACY_PROFILE", pr.name())]);
        assert_eq!(l, vec!["margins value false".to_string()], "SA_FAIL s5: unset under {}", pr.name());
    }
    assert_eq!(run_child(&[("ZKML_FWD5_MARGINS", "1")]), vec!["margins value true".to_string()], "SA_FAIL s5: open");
    assert_eq!(run_child(&[]), vec!["margins value false".to_string()], "SA_FAIL s5: open unset");
}
