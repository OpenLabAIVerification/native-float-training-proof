#![cfg(test)]
//! PRIVFIX1: 2 privacy fixes of the private row. DEV, not of record.
//! F1: `ZKML_FWD5_MARGINS` prints Secret-derived magnitudes: it refuses by name under every private profile.
//! F3: the A8 residual twin uploads the Secret attention sum and adopts `x + attn` as `Class::Secret` under hiding.

use crate::gpu1to1::core::B;
use zkml_verifier::profile::Profile;

/// The flag set refuses by name under each private profile with a fixed text; unset it reads off; the open
/// profile keeps the record flag (control).
#[cfg(feature = "cuda_kernels")]
#[test]
fn privfix1_margins_refused_under_private_profiles() {
    let mut n = 0;
    for p in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
        let e = crate::v4_route::flag_open_only_at("ZKML_FWD5_MARGINS", true, p).expect_err("must refuse");
        assert!(e.starts_with("ZKML_FWD5_MARGINS refused") && e.contains(p.name()), "{e}");
        assert_eq!(crate::v4_route::flag_open_only_at("ZKML_FWD5_MARGINS", false, p), Ok(false));
        n += 1;
    }
    assert_eq!(n, 3, "count of private profiles checked");
    assert_eq!(crate::v4_route::flag_open_only_at("ZKML_FWD5_MARGINS", true, Profile::Open), Ok(true), "open control");
    // Both readers go through the refusal (a reader that reads the plain flag is the planted fault).
    let fwd5 = include_str!("../fwd5.rs");
    let fi = include_str!("../../resident/model/faithful_inference.rs");
    assert!(fwd5.contains("flag_open_only(\"ZKML_FWD5_MARGINS\")") && fi.contains("flag_open_only(\"ZKML_FWD5_MARGINS\")"));
    assert!(!fwd5.contains("runtime::flag(\"ZKML_FWD5_MARGINS\")") && !fi.contains("runtime::flag(\"ZKML_FWD5_MARGINS\")"));
}

/// F6: the gate mode of the 1:1 port copies Secret data to plain host vectors in its oracle arms: set under each
/// private profile it refuses by name; unset it reads off; the open profile keeps it. The only reader goes through
/// the refusal (a plain read of the flag is the planted fault).
#[cfg(feature = "cuda_kernels")]
#[test]
fn privfix1_gate_mode_refused_under_private_profiles() {
    let mut n = 0;
    for p in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
        let e = crate::v4_route::flag_open_only_at("ZKML_1TO1_GATE", true, p).expect_err("must refuse");
        assert!(e.starts_with("ZKML_1TO1_GATE refused") && e.contains(p.name()), "{e}");
        assert_eq!(crate::v4_route::flag_open_only_at("ZKML_1TO1_GATE", false, p), Ok(false));
        n += 1;
    }
    assert_eq!(n, 3, "count of private profiles checked");
    assert_eq!(crate::v4_route::flag_open_only_at("ZKML_1TO1_GATE", true, Profile::Open), Ok(true), "open control");
    let flags = include_str!("../flags.rs");
    assert!(flags.contains("flag_open_only(\"ZKML_1TO1_GATE\")"), "gate_mode lost the refusal");
    assert!(!flags.contains("runtime::flag(\"ZKML_1TO1_GATE\")"), "gate_mode reads the plain flag");
    // Control: the scan sees a planted plain read.
    assert!(flags.replace("flag_open_only(\"ZKML_1TO1_GATE\")", "runtime::flag(\"ZKML_1TO1_GATE\")").contains("runtime::flag(\"ZKML_1TO1_GATE\")"));
}

/// Under hiding the class is Secret, else Work; the twin takes its class from that function for the upload and
/// for the sum (a scan); the sum is zero at its free with Secret and not scrubbed with Work (control); the values
/// equal the host field sum.
#[cfg(feature = "cuda_kernels")]
#[test]
fn privfix1_residual_twin_class_and_scrub() {
    use crate::gpu1to1::a8;
    use crate::gpu1to1::k2::Class;
    use crate::gpu_ntt::{GpuMatrix, SCRUB_READBACK};
    use crate::gpu_pipeline::{GpuPipeline, MIRROR_SCRUB_READBACK};
    assert_eq!(a8::residual_class(true), Class::Secret);
    assert_eq!(a8::residual_class(false), Class::Work);
    let src = include_str!("../a8.rs");
    let i = src.find("pub(crate) fn residual_twin_c").expect("residual_twin_c");
    let body = &src[i..i + src[i..].find("\n}\n").expect("end")];
    // The needle is split: the R-12 (c) census scans every line of a test file for the stream-less K2 call text.
    let upl = ["DevBuf::<B>::up", "load(attn, cls)"].concat();
    assert!(body.contains(&upl) && body.contains("dev_add_class(&xv, &av, cls == Class::Secret)"));
    assert!(!body.contains("Class::Work"), "the twin must not name Class::Work");
    let n = 4096usize;
    let mut s = 123u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s ^ (s >> 29)) % crate::spec_gl::P };
    let (xv, av): (Vec<u64>, Vec<u64>) = ((0..n).map(|_| next()).collect(), (0..n).map(|_| next()).collect());
    let want: Vec<u64> = xv.iter().zip(&av).map(|(&a, &b)| ((a as u128 + b as u128) % crate::spec_gl::P as u128) as u64).collect();
    let hostb: Vec<B> = av.iter().map(|&v| B::from(v)).collect();
    for (cls, scrubbed) in [(Class::Secret, true), (Class::Work, false)] {
        let mut p = GpuPipeline::new();
        let x = p.adopt_device(GpuMatrix::register(&xv).expect("register"), Vec::new(), true);
        SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
        MIRROR_SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
        let out = a8::residual_twin_c(&mut p, &x, &hostb, cls).expect("twin");
        assert_eq!(crate::backend::conv_to_u64(&p.materialize(&out)), want, "sum differs");
        drop(out);
        let back = SCRUB_READBACK.with(|c| c.borrow_mut().take());
        // The host mirror of the sum (the Vec the twin downloads) is wiped with the device block when the sum is secret.
        let mir = MIRROR_SCRUB_READBACK.with(|c| c.borrow_mut().take());
        if scrubbed {
            let back = back.expect("scrub hook did not run on the Secret sum");
            assert!(back.len() == n && back.iter().all(|&w| w == 0), "freed block not zero");
            let mir = mir.expect("the host mirror of the Secret sum was not wiped");
            assert!(mir.len() == n * 8 && mir.iter().all(|&b| b == 0), "host mirror not zero at the free");
        } else {
            assert!(back.is_none() && mir.is_none(), "control: the Work sum must not run the scrub");
        }
    }
}
