#![cfg(test)]
//! Unit tests for `a8::dev_cast_scratch` pinned cast D2H, bad-flag refusal,
//! and `PinSliceScrub` hiding hygiene (field-independent, runs on `field_k3`).

use super::*;
use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::gpu1to1::model::a8 as m;
use crate::gpu_ref_models::to_u64;

fn upload_u64(vals: &[u64]) -> DevBuf<B> {
    let bs: Vec<B> = vals.iter().map(|&x| B::from(x)).collect();
    DevBuf::<B>::upload_on(&bs, Class::Work, Stream::main()).expect("upload")
}

fn gen_vals(n: usize, wf: u32, seed: u64) -> Vec<u64> {
    let inv = m::pow2(-(wf as i32)).expect("pow2");
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407 ^ i as u64);
            let mag = (s >> 42) + 1; // nonzero finite magnitudes
            let v = m::gl_mul(mag, inv);
            if (s & 1) != 0 { m::gl_neg(v) } else { v }
        })
        .collect()
}

fn check_scratch_vs_pageable<T: Dyadic + std::fmt::Debug>(fmt: model::QFmt, vals: &[u64], wf: u32, tf: u32, hiding: bool) {
    let dev = upload_u64(vals);
    let view = dev.view();
    let nbytes = if fmt == model::QFmt::Fp8 { 1 } else { 2 };
    let mut sc = A8Scratch::default();
    let (gm_s, q_s, mir_s) = with_cast_table::<T, _>(fmt, |t| {
        dev_cast_scratch::<T>(&mut sc, &view, fmt, t, wf, tf, false, hiding)
    })
    .expect("dev_cast_scratch");

    let mut page_bytes = vec![0u8; vals.len() * nbytes];
    let (gm_p, q_p, mir_p) = with_cast_table::<T, _>(fmt, |t| {
        let gm = dev_cast_into(&view, fmt, &t.dev, wf, tf, &mut page_bytes)?;
        let (q, mir) = cast_host_values::<T>(fmt, &page_bytes, &t.host, false);
        Ok((gm, q, mir))
    })
    .expect("dev_cast_into");

    assert_eq!(gm_s.download_u64().expect("s dl"), gm_p.download_u64().expect("p dl"), "reembed mismatch {fmt:?}");
    assert_eq!(q_s, q_p, "dyadic codes mismatch {fmt:?}");
    assert_eq!(mir_s.iter().map(|&b| to_u64(b)).collect::<Vec<_>>(), mir_p.iter().map(|&b| to_u64(b)).collect::<Vec<_>>(), "mirror mismatch {fmt:?}");
}

/// R3(c): `dev_cast_scratch` equals pageable `dev_cast_into` + `cast_host_values`
/// on FP8 (pinned fast path <= 2 MiB), BF16 (pinned fast path <= 2 MiB), and
/// large FP8 (> 2 MiB fallback path).
#[test]
fn a8_pin_cast_equals_pageable_for_fp8_bf16_and_large() {
    for &(wf, tf) in &[(6u32, 6u32), (20, 14), (30, 14)] {
        let vals = gen_vals(4096, wf, 0x100 + wf as u64);
        check_scratch_vs_pageable::<Fp8>(model::QFmt::Fp8, &vals, wf, tf, true);
        check_scratch_vs_pageable::<Bf16>(model::QFmt::Bf16, &vals, wf, tf, true);
    }
    // > A8_CAST_PIN_MAX (2 MiB) exercises the large-cast branch.
    let large = gen_vals(A8_CAST_PIN_MAX + 128, 12, 0x999);
    check_scratch_vs_pageable::<Fp8>(model::QFmt::Fp8, &large, 12, 12, true);
    eprintln!("A8_PIN_CAST_EQ_PASS");
}

/// R3(c) + P3-1: bad-flag refusal (`DevErr::Shape("cast decode")`) fires on both
/// the pinned fast path (<= 2 MiB) and the large path (> 2 MiB), with an honest
/// positive control, full-byte-range error-exit scrub verification (FP8 576 B and
/// BF16 1,088 B) paired with an open-path control inside `sc.cast_pin`, and a
/// direct async-D2H `PinSliceScrub` (`synced == false`) drop-sync test.
#[test]
fn a8_pin_cast_refuses_bad_flag_on_pinned_and_large_paths() {
    let wf = 6u32;
    let inv = m::pow2(-6).expect("pow2");
    let bad = m::gl_mul(1 << 62, inv);

    // 1. Pinned fast path (<= 2 MiB): honest control succeeds, bad value refuses.
    let mut vals = vec![m::gl_mul(5, inv); 512];
    let ok_dev = upload_u64(&vals);
    let mut sc = A8Scratch::default();
    let ok = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
        dev_cast_scratch::<Fp8>(&mut sc, &ok_dev.view(), model::QFmt::Fp8, t, wf, wf, false, true)
    });
    assert!(ok.is_ok(), "honest control must pass on pinned path");

    vals[37] = m::gl_neg(bad);
    vals[200] = bad;
    let bad_view = upload_u64(&vals).view();
    for fmt in [model::QFmt::Fp8, model::QFmt::Bf16] {
        let want = vals.len() * if fmt == model::QFmt::Bf16 { 2 } else { 1 };
        // Control (`hiding = false`): bad-flag error wipes pin[0..8] but leaves landed codes in pin[64..64+want].
        let err_open = match fmt {
            model::QFmt::Fp8 => with_cast_table::<Fp8, _>(fmt, |t| {
                dev_cast_scratch::<Fp8>(&mut sc, &bad_view, fmt, t, wf, wf, false, false).map(|_| ())
            }),
            model::QFmt::Bf16 => with_cast_table::<Bf16, _>(fmt, |t| {
                dev_cast_scratch::<Bf16>(&mut sc, &bad_view, fmt, t, wf, wf, false, false).map(|_| ())
            }),
        };
        assert_eq!(err_open, Err(DevErr::Shape("cast decode")), "open pinned path bad flag {fmt:?}");
        assert!(!sc.cast_pin.ptr.is_null() && sc.cast_pin.cap >= 64 + want, "PinCast must cover 64 + {want} B");
        // SAFETY: `sc.cast_pin` is live and idle after `dev_cast_scratch` returned.
        let open_body = unsafe { std::slice::from_raw_parts(sc.cast_pin.ptr.add(64) as *const u8, want) };
        assert!(
            open_body.iter().any(|&x| x != 0),
            "control: bad-flag open exit must leave nonzero landed code bytes in sc.cast_pin ({fmt:?})"
        );

        // Hiding (`hiding = true`): bad-flag error wipes all `64 + want` bytes (576 B FP8, 1,088 B BF16).
        let err = match fmt {
            model::QFmt::Fp8 => with_cast_table::<Fp8, _>(fmt, |t| {
                dev_cast_scratch::<Fp8>(&mut sc, &bad_view, fmt, t, wf, wf, false, true).map(|_| ())
            }),
            model::QFmt::Bf16 => with_cast_table::<Bf16, _>(fmt, |t| {
                dev_cast_scratch::<Bf16>(&mut sc, &bad_view, fmt, t, wf, wf, false, true).map(|_| ())
            }),
        };
        assert_eq!(err, Err(DevErr::Shape("cast decode")), "pinned path bad flag {fmt:?}");
        // SAFETY: `sc.cast_pin` is live and idle after `dev_cast_scratch` returned.
        let b = unsafe { std::slice::from_raw_parts(sc.cast_pin.ptr as *const u8, 64 + want) };
        assert!(b.iter().all(|&x| x == 0), "PinCast not wiped over full 64+{want} B on error exit ({fmt:?})");
    }

    // 2. P3-1 direct check: `PinSliceScrub` drop with `synced == false` syncs async D2H before wiping.
    let pat: Vec<u64> = (1..=136u64).map(|i| 0x5A5A_0000_0000_0000 | i).collect();
    let pat_bytes = pat.len() * 8; // 64 B header + 1,024 B body = 1,088 B
    let pat_dev = upload_u64(&pat);
    let pin = sc.cast_pin.ensure(pat_bytes).expect("PinCast ensure");
    let st = Stream::main();
    // Control (`active = false, synced = false`): syncs D2H, wipes 0..8, leaves nonzero bytes in 64..pat_bytes.
    {
        let _g = PinSliceScrub { ptr: pin, len: pat_bytes, active: false, st, synced: false };
        // SAFETY: `pin` holds `pat_bytes` pinned bytes and `pat_dev` holds `pat_bytes` device bytes.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(pin as *mut _, pat_dev.ptr() as *const _, pat_bytes, 2, st.raw())
        };
        assert_eq!(rc, 0, "control async d2h rc {rc}");
    }
    // SAFETY: `PinSliceScrub::drop` synced `st` before returning.
    let (h_ctl, b_ctl) = unsafe {
        (
            std::slice::from_raw_parts(pin as *const u8, 8),
            std::slice::from_raw_parts(pin.add(64) as *const u8, pat_bytes - 64),
        )
    };
    assert!(h_ctl.iter().all(|&x| x == 0), "P3-1 control: header 0..8 must be wiped");
    assert!(b_ctl.iter().any(|&x| x != 0), "P3-1 control: async D2H must land nonzero bytes when active=false");
    // Hiding (`active = true, synced = false`): drop syncs `st` then wipes all `pat_bytes`.
    {
        let _g = PinSliceScrub { ptr: pin, len: pat_bytes, active: true, st, synced: false };
        // SAFETY: `pin` holds `pat_bytes` pinned bytes and `pat_dev` holds `pat_bytes` device bytes.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(pin as *mut _, pat_dev.ptr() as *const _, pat_bytes, 2, st.raw())
        };
        assert_eq!(rc, 0, "hiding async d2h rc {rc}");
    }
    // SAFETY: `PinSliceScrub::drop` synced `st` and wiped `0..pat_bytes`.
    let after_p31 = unsafe { std::slice::from_raw_parts(pin as *const u8, pat_bytes) };
    assert!(after_p31.iter().all(|&x| x == 0), "P3-1: synced=false drop must sync and wipe all {pat_bytes} B");

    // 3. Large path (> 2 MiB): bad value refuses by name as well.
    let mut big = vec![m::gl_mul(5, inv); A8_CAST_PIN_MAX + 64];
    big[A8_CAST_PIN_MAX + 17] = bad;
    let big_dev = upload_u64(&big);
    let err_big = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
        dev_cast_scratch::<Fp8>(&mut sc, &big_dev.view(), model::QFmt::Fp8, t, wf, wf, false, true).map(|_| ())
    });
    assert_eq!(err_big, Err(DevErr::Shape("cast decode")), "large path bad flag");
    eprintln!("A8_PIN_CAST_REFUSE_PASS");
}

/// R3(c): `PinCast` bytes read all zero after return under `hiding = true`,
/// with `hiding = false` positive control showing nonzero code bytes landed in
/// `pin[64..64+want]` while `pin[0..8]` is always cleared; `ak3_mem::trim_pool`
/// releases both `A8_SCRATCH` (`k2::DevBuf` + pinned host) and `ak3_mem::POOL`.
#[test]
fn a8_pin_cast_scrubs_pinned_bytes_under_hiding_with_open_control() {
    let vals = gen_vals(2048, 12, 0x5A5A);
    let view = upload_u64(&vals).view();
    let want = vals.len();
    let mut sc = A8Scratch::default();

    // Positive control (`hiding = false`): pin[0..8] cleared, pin[64..64+want] holds nonzero codes.
    let (_gm0, q0, _) = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
        dev_cast_scratch::<Fp8>(&mut sc, &view, model::QFmt::Fp8, t, 12, 12, false, false)
    })
    .expect("open cast");
    assert!(!sc.cast_pin.ptr.is_null() && sc.cast_pin.cap >= 64 + want, "pinned fast path must allocate PinCast");
    // SAFETY: `sc.cast_pin` holds >= `64 + want` pinned bytes and is idle after return.
    let (head0, body0) = unsafe {
        (
            std::slice::from_raw_parts(sc.cast_pin.ptr as *const u8, 8).to_vec(),
            std::slice::from_raw_parts(sc.cast_pin.ptr.add(64) as *const u8, want).to_vec(),
        )
    };
    assert!(head0.iter().all(|&x| x == 0), "bad header slot must always be cleared");
    assert!(body0.iter().any(|&x| x != 0), "control: open path must show landed nonzero codes in pin[64..64+want]");
    let expected_codes: Vec<u8> = q0.iter().map(|v| v.to_bits() as u8).collect();
    assert_eq!(body0, expected_codes, "control: pin[64..64+want] must match returned codes");

    // Hiding path (`hiding = true`): entire `0..64+want` reads zero after return.
    let (_gm1, q1, _) = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
        dev_cast_scratch::<Fp8>(&mut sc, &view, model::QFmt::Fp8, t, 12, 12, false, true)
    })
    .expect("hiding cast");
    assert_eq!(q0, q1);
    // SAFETY: `sc.cast_pin` holds >= `64 + want` pinned bytes and is idle after return.
    let wiped = unsafe { std::slice::from_raw_parts(sc.cast_pin.ptr as *const u8, 64 + want) };
    assert!(wiped.iter().all(|&x| x == 0), "PinCast must read all zero after return under hiding = true");

    // Observable `ak3_mem::trim_pool()` invariant: both `A8_SCRATCH` and `ak3_mem::POOL`
    // are populated before `trim_pool()` (control) and both are empty/drained after.
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    A8_SCRATCH.with(|cell| {
        let mut tls = cell.borrow_mut();
        let _ = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
            dev_cast_scratch::<Fp8>(&mut tls, &view, model::QFmt::Fp8, t, 12, 12, false, true)
        })
        .expect("tls cast");
        assert!(tls.cast_bad.is_some() && tls.cast_bits.is_some() && !tls.cast_pin.ptr.is_null());
    });
    let work_s = crate::gpu1to1::ak3_mem::Stream::compute();
    let work_buf = crate::gpu1to1::ak3_mem::DevBuf::<u64>::zeroed_on(1024, crate::gpu1to1::ak3_mem::Class::Work, work_s)
        .expect("ak3_mem Work alloc");
    drop(work_buf);
    assert!(
        crate::gpu1to1::ak3_mem::pooled_bytes() >= 8192,
        "control: ak3_mem::POOL must hold dropped Work block before trim_pool"
    );
    crate::gpu1to1::ak3_mem::trim_pool();
    A8_SCRATCH.with(|cell| {
        let tls = cell.borrow();
        assert!(
            tls.cast_bad.is_none() && tls.cast_bits.is_none() && tls.cast_pin.ptr.is_null(),
            "trim_pool must release A8_SCRATCH"
        );
    });
    assert_eq!(crate::gpu1to1::ak3_mem::pooled_bytes(), 0, "trim_pool must drain ak3_mem::POOL");
    eprintln!("A8_PIN_CAST_SCRUB_PASS want={want}");
}

/// G-12: `trim_device_pool` drops device scratch & `ak3_mem::POOL` while retaining the 2 MiB
/// `cast_pin` across layers; `trim_pool` releases `cast_pin` at proof end; `Bf16DevCodes` live
/// owner count returns to 0 on drop and `download_bf16` increments the fallback counter.
#[test]
fn trim_device_pool_retains_pin_cast_and_bf16_dev_codes_counters() {
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    let vals = gen_vals(2048, 12, 0xCAFE_1234);
    let dev = upload_u64(&vals);
    let view = dev.view();
    A8_SCRATCH.with(|cell| {
        let mut tls = cell.borrow_mut();
        let _ = with_cast_table::<Fp8, _>(model::QFmt::Fp8, |t| {
            dev_cast_scratch::<Fp8>(&mut tls, &view, model::QFmt::Fp8, t, 12, 12, false, true)
        })
        .expect("tls cast");
        assert!(tls.cast_bad.is_some() && tls.cast_bits.is_some() && !tls.cast_pin.ptr.is_null());
    });
    let work_s = crate::gpu1to1::ak3_mem::Stream::compute();
    let work_buf = crate::gpu1to1::ak3_mem::DevBuf::<u64>::zeroed_on(1024, crate::gpu1to1::ak3_mem::Class::Work, work_s)
        .expect("ak3_mem Work alloc");
    drop(work_buf);
    assert!(crate::gpu1to1::ak3_mem::pooled_bytes() >= 8192);

    // Per-layer trim: frees device scratch and pool, keeps <= 2 MiB cast_pin.
    crate::gpu1to1::ak3_mem::trim_device_pool();
    A8_SCRATCH.with(|cell| {
        let tls = cell.borrow();
        assert!(
            tls.cast_bad.is_none() && tls.cast_bits.is_none(),
            "trim_device_pool must drop device scratch buffers"
        );
        assert!(
            !tls.cast_pin.ptr.is_null() && tls.cast_pin.cap <= A8_CAST_PIN_MAX + 64,
            "trim_device_pool must retain <= 2 MiB + 64 B cast_pin across layers"
        );
    });
    assert_eq!(crate::gpu1to1::ak3_mem::pooled_bytes(), 0, "trim_device_pool must drain ak3_mem::POOL");

    // Proof-end trim: releases cast_pin too.
    crate::gpu1to1::ak3_mem::trim_pool();
    A8_SCRATCH.with(|cell| {
        let tls = cell.borrow();
        assert!(tls.cast_pin.ptr.is_null(), "trim_pool must free cast_pin at proof end");
    });

    // Bf16DevCodes live owner counter + download_bf16 fallback counter (G-12).
    let live0 = crate::gpu1to1::wf_codes::bf16_dev_codes_live();
    let fb0 = crate::gpu1to1::wf_codes::bf16_dev_download_fallbacks();
    let buf = crate::gpu1to1::k2::DevBuf::<u8>::zeroed_on(
        64,
        crate::gpu1to1::k2::Class::Secret,
        crate::gpu1to1::k2::Stream::main(),
    )
        .expect("secret dev buf");
    let codes = crate::gpu1to1::wf_codes::Bf16DevCodes::from_dev_buf(buf, 32);
    assert_eq!(crate::gpu1to1::wf_codes::bf16_dev_codes_live(), live0 + 1, "control: live owner tracked");
    let clone = codes.clone();
    assert_eq!(crate::gpu1to1::wf_codes::bf16_dev_codes_live(), live0 + 1, "clone shares 1 owner");
    let dl = codes.download_bf16().expect("download_bf16");
    assert_eq!(dl.len(), 32);
    assert_eq!(crate::gpu1to1::wf_codes::bf16_dev_download_fallbacks(), fb0 + 1, "fallback counted");
    drop(codes);
    assert_eq!(crate::gpu1to1::wf_codes::bf16_dev_codes_live(), live0 + 1, "clone keeps owner alive");
    drop(clone);
    assert_eq!(crate::gpu1to1::wf_codes::bf16_dev_codes_live(), live0, "owner count returns to baseline");
}
