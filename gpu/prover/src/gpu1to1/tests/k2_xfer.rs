#![cfg(test)]
//! Unit tests for `k2::xfer::adopt_batch` and borrowed-slab `set_secret` guards.

use super::*;
use crate::gpu_ntt::GpuMatrix;
use crate::gpu_pipeline::GpuPipeline;
use crate::gpu_ref_models::to_u64;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn make_words(len: usize, seed: u64) -> Vec<B> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|i| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407 ^ i as u64);
            // Keep canonical (< Goldilocks p = 2^64 - 2^32 + 1).
            B::from(x & 0x7FFF_FFFF_FFFF_FFFF)
        })
        .collect()
}

fn d2h_words(ptr: *const u64, n: usize) -> Vec<u64> {
    let mut out = vec![0xDEAD_BEEF_DEAD_BEEFu64; n];
    if n == 0 {
        return out;
    }
    let s = Stream::copy();
    // SAFETY: `ptr` holds `n` u64s on device; `out` holds `n` u64s on host.
    let rc = unsafe { ffi::zkml_1to1_k2_d2h_by(out.as_mut_ptr() as *mut c_void, ptr as *const c_void, 8 * n, s.raw(), 0) };
    assert_eq!(rc, 0, "d2h_words rc {rc}");
    out
}

struct ResetSkipPad(bool);
impl Drop for ResetSkipPad {
    fn drop(&mut self) {
        set_skip_pad_zero_for_test(self.0);
    }
}

/// R3(b): `adopt_batch` equals per-item `GpuMatrix::register` across aligned,
/// unaligned, and 3-chunk (> 32 MiB, reuses dirty slot 0) sizes, zeroes every
/// inter-matrix alignment pad on GPU (with a real `SKIP_PAD_ZERO` GPU pad-leak
/// control), and wipes the pinned ring slots on return (`slots_zero()`).
#[test]
fn adopt_batch_equals_per_item_register_and_zeroes_pads_and_slots() {
    // 2 full 16 MiB ring slots + tail forces 3 chunks so chunk 2 reuses dirty slot 0.
    let slot_words = SLOT_BYTES / 8;
    let lens = [1usize, 7, 31, 32, 33, 255, 4099, slot_words, slot_words, 19];
    let items: Vec<Vec<B>> = lens.iter().enumerate().map(|(k, &n)| make_words(n, 0xA100 + k as u64)).collect();
    let refs: Vec<&[B]> = items.iter().map(Vec::as_slice).collect();

    let mats = adopt_batch(&refs).expect("adopt_batch");
    assert_eq!(mats.len(), items.len());

    let mut compared_words = 0usize;
    let mut checked_pads = 0usize;
    for (k, (m, src)) in mats.iter().zip(&items).enumerate() {
        assert_eq!(m.len_u64(), src.len(), "item {k}: len mismatch");
        let got = m.download_u64().expect("adopt download");
        let want_u64: Vec<u64> = src.iter().map(|&b| to_u64(b)).collect();
        // Register compare on all distinct small/edge sizes + first large chunk.
        if src.len() <= 4099 || k == 7 {
            let reg = GpuMatrix::register(&want_u64).expect("GpuMatrix::register");
            let reg_u64 = reg.download_u64().expect("register download");
            assert_eq!(got, reg_u64, "item {k}: adopt_batch differs from GpuMatrix::register");
        }
        assert_eq!(got, want_u64, "item {k}: adopt_batch differs from canonical source");
        compared_words += src.len();

        // Check every inter-matrix 256-byte alignment pad word on GPU is zero.
        let aligned = src.len().next_multiple_of(32);
        let pad_len = aligned - src.len();
        if pad_len > 0 {
            // SAFETY: `adopt_batch` allocates `aligned` u64s per item inside the slab.
            let pad_ptr = unsafe { m.dev_ptr().add(src.len()) };
            let pad = d2h_words(pad_ptr, pad_len);
            assert!(
                pad.iter().all(|&w| w == 0),
                "item {k}: nonzero inter-matrix alignment pad: {pad:?}"
            );
            checked_pads += pad_len;
        }
    }
    assert!(compared_words > 2 * slot_words, "3-chunk batch must exceed 2 ring slots (32 MiB)");
    assert!(checked_pads > 0, "must check nonzero alignment pad words");
    drop(mats);

    // Pinned ring slots must read all zero under the slot lock after `adopt_batch` returns.
    assert_eq!(slots_zero(), Some(true), "pinned ring slots not wiped after adopt_batch");

    // Failing control: skipping the pad zero fill on a 3-chunk batch lets dirty
    // slot 0 bytes from chunk 0 leak into item 2's GPU alignment pad on chunk 2.
    let c0 = vec![B::from(0x1234_5678_9ABC_DEF1u64); slot_words];
    let c1 = vec![B::from(0x2345_6789_ABCD_EF02u64); slot_words];
    let tail = make_words(19, 0xD00D);
    let bad_pad = {
        let _reset = ResetSkipPad(set_skip_pad_zero_for_test(true));
        let bad_mats = adopt_batch(&[c0.as_slice(), c1.as_slice(), tail.as_slice()]).expect("control adopt_batch");
        let pad_len = tail.len().next_multiple_of(32) - tail.len();
        // SAFETY: `adopt_batch` allocates `aligned` u64s for `tail` inside the slab.
        let pad_ptr = unsafe { bad_mats[2].dev_ptr().add(tail.len()) };
        d2h_words(pad_ptr, pad_len)
    };
    assert!(
        bad_pad.iter().any(|&w| w != 0),
        "control: skipping pad zeroing on reused slot 0 must leak nonzero bytes into GPU pad"
    );
    assert_eq!(slots_zero(), Some(true), "pinned ring slots must stay wiped after control");
    eprintln!("K2_XFER_ADOPT_PASS items={} words={compared_words} pads={checked_pads}", items.len());
}

/// R3(b) controls: empty batch returns empty `Vec`; any empty item is refused
/// by name in `adopt_batch`; a 1-word-short slab-adopted weight through
/// `restore_device_batch` triggers the production `witness_gemm: b shape` refusal.
#[test]
fn adopt_batch_refuses_empty_and_short_item_controls() {
    assert!(adopt_batch(&[]).expect("empty batch").is_empty());

    let a = make_words(64, 0xB1);
    let b = make_words(33, 0xB2);
    let e1 = adopt_batch(&[a.as_slice(), &[], b.as_slice()]).err().expect("empty middle item must refuse");
    assert!(format!("{e1:?}").contains("k2::adopt_batch: empty item"), "unexpected err: {e1:?}");
    let e2 = adopt_batch(&[&[]]).err().expect("single empty item must refuse");
    assert!(format!("{e2:?}").contains("k2::adopt_batch: empty item"), "unexpected err: {e2:?}");

    // Real production short-item refusal through `restore_device_batch` -> `witness_gemm_scaled`:
    // full 4x4 weight (16 words) succeeds while 1-word-short sibling (15 words) in the same
    // slab panics at the production shape guard (`gpu_pipeline.rs:2879`).
    let mut pipe = GpuPipeline::new();
    let a_vals: Vec<B> = (1..=16u64).map(B::from).collect();
    let b_full: Vec<B> = (1..=16u64).map(|x| B::from(x + 16)).collect();
    let b_short: Vec<B> = b_full[..b_full.len() - 1].to_vec();
    let a_dev = pipe.upload_base(&a_vals);
    let mut r_full = pipe.upload_base(&b_full);
    let mut r_short = pipe.upload_base(&b_short);
    r_full.release_device();
    r_short.release_device();
    pipe.restore_device_batch(&mut [&mut r_full, &mut r_short]);
    assert!(r_full.on_device() && r_short.on_device(), "both weights must be slab-adopted on device");

    let honest_out = pipe.witness_gemm_scaled(&a_dev, &r_full, None, None, 2, 2, 2);
    assert_eq!(honest_out.len(), 16, "control: full-length slab weight must pass witness_gemm_scaled");

    let refused = catch_unwind(AssertUnwindSafe(|| {
        let _ = pipe.witness_gemm_scaled(&a_dev, &r_short, None, None, 2, 2, 2);
    }));
    let msg = refused.err().expect("1-word-short slab weight must be refused by witness_gemm_scaled");
    let text = msg.downcast_ref::<&str>().copied().or_else(|| msg.downcast_ref::<String>().map(String::as_str)).unwrap_or("");
    assert!(text.contains("witness_gemm: b shape"), "unexpected short-item refusal: {text}");
    eprintln!("K2_XFER_REFUSE_PASS");
}

/// P2-4: `GpuMatrix::set_secret` and `DeviceResident::mark_secret` panic on a
/// borrowed slab matrix from `adopt_batch`, while an owned `GpuMatrix::register`
/// buffer succeeds as the positive control.
#[test]
fn adopt_batch_borrowed_slab_refuses_set_secret_and_mark_secret() {
    let a = make_words(64, 0xC1);
    let b = make_words(96, 0xC2);

    // 1. Direct `GpuMatrix::set_secret` on an `adopt_batch` borrowed slab must panic by name.
    let mut mats = adopt_batch(&[a.as_slice(), b.as_slice()]).expect("adopt_batch");
    let r1 = catch_unwind(AssertUnwindSafe(|| {
        mats[0].set_secret();
    }));
    let msg1 = r1.err().expect("set_secret must refuse a borrowed slab matrix");
    let s1 = msg1.downcast_ref::<&str>().copied().or_else(|| msg1.downcast_ref::<String>().map(String::as_str)).unwrap_or("");
    assert!(s1.contains("GpuMatrix::set_secret refused on a borrowed slab matrix"), "unexpected panic: {s1}");
    assert!(!mats[0].is_secret(), "secret flag must stay false after refusal");
    drop(mats);

    // 2. End-to-end `GpuPipeline::restore_device_batch` -> `DeviceResident::mark_secret` must refuse.
    let mut pipe = GpuPipeline::new();
    let mut r0 = pipe.upload_base(&a);
    let mut r1_res = pipe.upload_base(&b);
    r0.release_device();
    r1_res.release_device();
    pipe.restore_device_batch(&mut [&mut r0, &mut r1_res]);
    let r2 = catch_unwind(AssertUnwindSafe(|| {
        let _ = r0.mark_secret();
    }));
    let msg2 = r2.err().expect("DeviceResident::mark_secret must refuse a slab-adopted weight");
    let s2 = msg2.downcast_ref::<&str>().copied().or_else(|| msg2.downcast_ref::<String>().map(String::as_str)).unwrap_or("");
    assert!(s2.contains("GpuMatrix::set_secret refused on a borrowed slab matrix"), "unexpected panic: {s2}");

    // 3. Positive control: sole-owner `GpuMatrix::register` allows `set_secret`.
    let raw: Vec<u64> = a.iter().map(|&x| to_u64(x)).collect();
    let mut owned = GpuMatrix::register(&raw).expect("register");
    assert!(!owned.is_secret());
    owned.set_secret();
    assert!(owned.is_secret(), "control: owned matrix set_secret must succeed");
    eprintln!("K2_XFER_BORROWED_SECRET_REFUSED_PASS");
}
