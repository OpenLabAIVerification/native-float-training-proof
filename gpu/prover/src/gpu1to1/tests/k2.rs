#![cfg(test)]
//! K2: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case prints `[K2-GK] pass <name>` or `[K2-GK] FAIL <name>: <why>`.
//! Forced-error cases need `--features gk_test`; without it they fail.

use crate::gpu1to1::core::{B, DevElem, DevErr, E};
use crate::gpu1to1::k2::{self, Class, DevBuf, Origin, SecretBuf, Stream};
use crate::gpu1to1::model::k2 as m;
use std::ffi::c_void;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Edge,
    Fallback,
    Census,
}

struct Case {
    kind: Kind,
    name: &'static str,
    run: fn() -> Result<(), String>,
}

/// The cases: the `edges::k2` set first, then these.
const CASES: &[Case] = &[
    Case { kind: Kind::Edge, name: "l15_edges_k2_equal_their_models", run: l15_edges },
    Case { kind: Kind::Edge, name: "round_trip_every_elem_both_paths", run: round_trip_every_elem },
    Case { kind: Kind::Edge, name: "round_trip_staged_floors_1", run: round_trip_staged_floors },
    Case { kind: Kind::Edge, name: "round_trip_above_pin_floors", run: round_trip_above_floors },
    Case { kind: Kind::Edge, name: "devbuf_api_flag_path", run: devbuf_api },
    Case { kind: Kind::Edge, name: "secret_drop_zeroes_the_block", run: secret_drop_zeroes },
    Case { kind: Kind::Edge, name: "secret_counters_by_origin", run: secret_counters },
    Case { kind: Kind::Edge, name: "secret_check_against_host", run: secret_check },
    Case { kind: Kind::Edge, name: "secret_view_outlives_and_poison", run: secret_view_poison },
    Case { kind: Kind::Edge, name: "drop_on_rayon_worker_is_deferred", run: worker_drop_deferred },
    Case { kind: Kind::Edge, name: "pin_matrix_view_drop_on_worker", run: worker_drop_matrix },
    Case { kind: Kind::Edge, name: "copy_stream", run: copy_stream },
    Case { kind: Kind::Edge, name: "mirror_fingerprint_matches_pin", run: mirror_fp },
    Case { kind: Kind::Edge, name: "mirror_publish_lookup", run: mirror_publish_lookup },
    Case { kind: Kind::Edge, name: "mirror_secret_publish_refused", run: mirror_secret_refused },
    Case { kind: Kind::Edge, name: "mirror_address_reuse", run: mirror_address_reuse },
    Case { kind: Kind::Edge, name: "mirror_u64_i64_keys", run: mirror_int_keys },
    Case { kind: Kind::Edge, name: "mirror_lru_order_skips_held", run: mirror_lru },
    Case { kind: Kind::Edge, name: "mirror_nested_scopes_forget", run: mirror_scopes },
    Case { kind: Kind::Edge, name: "mirror_view_or_upload", run: mirror_view_or_upload },
    Case { kind: Kind::Edge, name: "mirror_owner_ends_state_drop_scope_miss", run: mirror_owner_ends },
    Case { kind: Kind::Edge, name: "mirror_scope_nest_twice_ended_and_workers", run: mirror_scope_threads },
    Case { kind: Kind::Edge, name: "cap_pressure_evicts_then_overcap", run: cap_pressure },
    Case { kind: Kind::Edge, name: "registry_bound_evicts_then_overcap", run: registry_bound },
    Case { kind: Kind::Edge, name: "pool_class_map_equals_model", run: pool_class_map },
    Case { kind: Kind::Edge, name: "pool_reuse_equals_model", run: pool_reuse },
    Case { kind: Kind::Edge, name: "pool_free_cap_and_secret_unpooled", run: pool_free_cap },
    Case { kind: Kind::Edge, name: "pressure_planted_sequence_equals_model", run: planted_pressure },
    Case { kind: Kind::Edge, name: "xfer_twins_equal_pin_on_l15_fills_and_10_6_lengths", run: xfer_edges },
    Case { kind: Kind::Edge, name: "xfer_twins_off_canonical_limbs_equal_pin", run: xfer_off_canonical },
    Case { kind: Kind::Edge, name: "xfer_twins_equal_pin_with_floors_all", run: xfer_floors_all },
    Case { kind: Kind::Edge, name: "r12_stream_forms_round_trip_and_wipe", run: stream_forms },
    Case { kind: Kind::Edge, name: "r12_slab_lifo_mark_release_reuse", run: slab_lifo },
    Case { kind: Kind::Edge, name: "r13_two_stream_poison_gate", run: r13_poison_gate },
    Case { kind: Kind::Edge, name: "r13_writer_on_b_poison_gate", run: r13_writer_gate },
    Case { kind: Kind::Edge, name: "r13_reuse_waits_for_the_scrub", run: r13_reuse_wait },
    Case { kind: Kind::Edge, name: "r13_drop_without_stream", run: r13_drop_without_stream },
    Case { kind: Kind::Edge, name: "r12_a7_slab_forms_equal_block_forms", run: a7_slab_equal },
    Case { kind: Kind::Edge, name: "r12_a_setup_from_the_plan_no_lazy_slab", run: setup_planned_case },
    Case { kind: Kind::Edge, name: "r12_k5_slab_commit_equals_block_commit", run: k5_slab_equal },
    Case { kind: Kind::Edge, name: "r12_g_plan_high_water_holds_over_plan_falls_back", run: plan_high_water },
    Case { kind: Kind::Edge, name: "r12_g_v1_over_plan_is_a_fault", run: v1_over_plan_fault },
    Case { kind: Kind::Edge, name: "r12_b0_host_store_round_trip_pinned_scrub_cap", run: host_store_case },
    Case { kind: Kind::Edge, name: "r12_b0_held_pinned_scrub_mirror_and_flag_off", run: held_case },
    Case { kind: Kind::Edge, name: "r12_b0_prover_state_secrets_in_the_store", run: state_in_store },
    Case { kind: Kind::Edge, name: "r12_b0_host_pool_release_scrubs_and_reuses", run: host_pool_case },
    Case { kind: Kind::Edge, name: "r12_b0_host_pool_trim_frees_idle_chunks_only", run: host_pool_trim },
    Case { kind: Kind::Edge, name: "r12_b0_held_fill_panic_scrubs_and_gives_back", run: held_fill_panic },
    Case { kind: Kind::Edge, name: "r12_d_xfer_ring_panic_wipes_the_slots", run: xfer_ring_panic },
    Case { kind: Kind::Edge, name: "r12_c_k5_slab_commit_on_the_callers_stream", run: k5_slab_streams },
    Case { kind: Kind::Edge, name: "r11_capture_slab_read_replay_twice", run: cap_slab_read },
    Case { kind: Kind::Edge, name: "r11_capture_fork_join_two_streams", run: cap_fork_join },
    Case { kind: Kind::Edge, name: "r11_capture_replay_over_a_reused_region", run: cap_reused_region },
    Case { kind: Kind::Edge, name: "r11_capture_refuses_every_k2_call", run: cap_refuses },
    Case { kind: Kind::Edge, name: "r13_release_to_refusal_fails_the_proof", run: refusal_fails_the_proof },
    Case { kind: Kind::Edge, name: "r12_a_v1_with_no_slab_refuses_to_prove", run: v1_no_slab_refuses },
    Case { kind: Kind::Edge, name: "r12_b0_registered_message_leaves_the_device", run: registered_msg_off_device },
    Case { kind: Kind::Fallback, name: "r12_slab_hot_path_makes_no_malloc_free_or_sync", run: slab_no_driver_calls },
    Case { kind: Kind::Fallback, name: "l15_edges_k2_fault_at_each_step", run: l15_faults },
    Case { kind: Kind::Fallback, name: "huge_alloc_gives_alloc_err", run: huge_alloc },
    Case { kind: Kind::Fallback, name: "byte_count_overflow_gives_shape", run: overflow_shape },
    Case { kind: Kind::Fallback, name: "alloc_on_worker_refused", run: alloc_on_worker },
    Case { kind: Kind::Fallback, name: "forced_error_each_ffi_step", run: forced_each_step },
    Case { kind: Kind::Fallback, name: "xfer_forced_error_each_chunk_falls_back_clean", run: xfer_forced },
    Case { kind: Kind::Fallback, name: "r12_b0_host_fallback_chunk_keeps_the_advice", run: host_fallback_advice },
    Case { kind: Kind::Fallback, name: "r12_d_xfer_slots_keep_the_advice_or_are_refused", run: xfer_slots_advice },
    Case { kind: Kind::Fallback, name: "r12_d_pin_staging_pool_keeps_the_advice_or_is_refused", run: pin_pool_advice },
    Case { kind: Kind::Fallback, name: "r12_b0_held_store_refusal_spills_scrubbed", run: held_store_refusal },
    Case { kind: Kind::Fallback, name: "rsc3_k5_encoding_page_copy_scrubbed_or_absent", run: k5_page_copies },
    Case { kind: Kind::Fallback, name: "rsc3_k2_secret_host_copies_scrubbed", run: k2_secret_page_copies },
    Case { kind: Kind::Census, name: "in_use_and_peak_counters", run: counters },
    Case { kind: Kind::Census, name: "cap_bytes", run: cap },
    Case { kind: Kind::Census, name: "classes_views_generations", run: classes_views },
    Case { kind: Kind::Census, name: "xfer_census_fires_and_skips_before_the_probe", run: xfer_census },
    Case { kind: Kind::Census, name: "bench_step16_transfers_if_l5_bench", run: bench_step16 },
];

const DEV_LENS: &[usize] = &[0, 1, 7, 4095, 4096, (1 << 20) + 3];

unsafe extern "C" {
    fn zkml_xfer_set_floors(h2d: usize, d2h: usize);
}

fn run(kind: Kind, label: &str) {
    let sel: Vec<&Case> = CASES.iter().filter(|c| c.kind == kind).collect();
    assert!(!sel.is_empty(), "k2: no {label} cases");
    let mut fails = Vec::new();
    for c in sel {
        match (c.run)() {
            Ok(()) => println!("[K2-GK] pass {}", c.name),
            Err(e) => {
                println!("[K2-GK] FAIL {}: {e}", c.name);
                fails.push(c.name);
            }
        }
    }
    assert!(fails.is_empty(), "k2 {label}: failed cases {fails:?}");
}

fn ensure(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(what()) }
}

fn dev<T>(r: Result<T, DevErr>, at: &str) -> Result<T, String> {
    r.map_err(|e| format!("{at}: {e:?}"))
}

/// A pin device call after a K2 error must still pass.
fn pin_call_passes() -> Result<(), String> {
    let rc = crate::gpu1to1::k2_ffi::clear_error();
    ensure(rc == 0, || format!("a CUDA error was left pending: rc={rc}"))?;
    let v: Vec<u64> = (0..4099u64).map(|i| i.wrapping_mul(0x9e37_79b9) % m::P).collect();
    let g = crate::gpu_ntt::GpuMatrix::register(&v).ok_or("pin register failed")?;
    let back = g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?;
    ensure(back == v, || "pin round trip differs".into())
}

fn one_trip<T: DevElem + m::ModelLayout + PartialEq>(v: &[T], pinned: bool) -> Result<(), String> {
    let b = dev(DevBuf::<T>::alloc(v.len(), Class::Work), "alloc")?;
    let mut bytes = vec![0u8; v.len() * T::BYTES];
    T::pack(v, &mut bytes);
    ensure(bytes == T::model_bytes(v), || "pack != model".into())?;
    if !bytes.is_empty() {
        dev(k2::h2d_bytes_by(b.ptr() as *mut c_void, &bytes, pinned, "t"), "h2d")?;
    }
    let mut back = vec![0xEEu8; bytes.len()];
    if !back.is_empty() {
        dev(k2::d2h_bytes_by(&mut back, b.ptr() as *const c_void, pinned, "t"), "d2h")?;
    }
    ensure(back == bytes, || "device bytes differ".into())?;
    ensure(T::unpack(&back) == v, || "unpack differs".into())
}

fn trips_all(lens: &[usize], pinned: bool) -> Result<(), String> {
    for &n in lens {
        let s = 0xA11 ^ n as u64;
        let tag = |t: &str| format!("{t} n={n} pinned={pinned}");
        one_trip(&m::sample_b(n, s), pinned).map_err(|e| format!("{}: {e}", tag("B")))?;
        one_trip(&m::sample_e(n, s), pinned).map_err(|e| format!("{}: {e}", tag("E")))?;
        one_trip(&m::sample_s(n, s), pinned).map_err(|e| format!("{}: {e}", tag("S")))?;
        one_trip(&m::sample_u64(n, s), pinned).map_err(|e| format!("{}: {e}", tag("u64")))?;
        one_trip(&m::sample_u32(n, s), pinned).map_err(|e| format!("{}: {e}", tag("u32")))?;
        one_trip(&m::sample_i64(n, s), pinned).map_err(|e| format!("{}: {e}", tag("i64")))?;
        one_trip(&m::sample_u8(n, s), pinned).map_err(|e| format!("{}: {e}", tag("u8")))?;
        one_trip(&m::sample_digest(n, s), pinned).map_err(|e| format!("{}: {e}", tag("Digest")))?;
    }
    Ok(())
}

fn round_trip_every_elem() -> Result<(), String> {
    trips_all(DEV_LENS, false)?;
    trips_all(DEV_LENS, true)
}

/// Floors at 1 byte: every pinned copy takes the staged path (`all` mode).
fn round_trip_staged_floors() -> Result<(), String> {
    // SAFETY: plain setters of the pin's floors; restored below.
    unsafe { zkml_xfer_set_floors(1, 1) };
    let r = trips_all(DEV_LENS, true);
    unsafe { zkml_xfer_set_floors(usize::MAX, usize::MAX) };
    r
}

/// 2^24 + 5 u64 = 128 MiB + 40 B: above both default floors (128, 32 MiB).
fn round_trip_above_floors() -> Result<(), String> {
    let n = (1 << 24) + 5;
    for pinned in [false, true] {
        one_trip(&m::sample_u64(n, 77), pinned).map_err(|e| format!("u64 2^24+5 pinned={pinned}: {e}"))?;
    }
    Ok(())
}

fn devbuf_api() -> Result<(), String> {
    for &n in DEV_LENS {
        let v = m::sample_e(n, 3 + n as u64);
        for class in [Class::Work, Class::Persist, Class::Secret] {
            let b = dev(DevBuf::upload(&v, class), "upload")?;
            ensure(b.len() == n && b.class() == class, || format!("n={n}: len or class"))?;
            ensure(dev(b.download(), "download")? == v, || format!("n={n} {class:?}: download"))?;
            let mut out = vec![E::new(B::from(9u64), B::from(0u64)); n];
            dev(b.download_into(&mut out), "download_into")?;
            ensure(out == v, || format!("n={n}: download_into"))?;
            let mut short = vec![E::new(B::from(0u64), B::from(0u64)); n + 1];
            ensure(matches!(b.download_into(&mut short), Err(DevErr::Shape(_))), || "length check".into())?;
        }
        let z = dev(DevBuf::<u64>::zeroed(n, Class::Work), "zeroed")?;
        ensure(dev(z.download(), "zeroed dl")?.iter().all(|&x| x == 0), || format!("n={n}: zeroed"))?;
    }
    Ok(())
}

/// Frees a Secret block, then takes the same address back and reads it.
fn secret_drop_zeroes() -> Result<(), String> {
    let n = 1 << 16;
    let ones = vec![u64::MAX; n];
    for _ in 0..8 {
        let s = dev(DevBuf::upload(&ones, Class::Secret), "upload")?;
        let p = s.ptr() as usize;
        drop(s);
        k2::drain_quarantine();
        let w = dev(DevBuf::<u64>::alloc(n, Class::Work), "realloc")?;
        if w.ptr() as usize == p {
            let back = dev(w.download(), "download")?;
            return ensure(back.iter().all(|&x| x == 0), || "freed Secret block was not zeroed".into());
        }
    }
    Err("the driver never gave the freed address back; cannot observe".into())
}

fn gate() -> bool {
    crate::gpu1to1::flags::gate_mode()
}

/// The counter deltas of `f`, as (zero, reused, mismatched).
fn priv_delta(f: impl FnOnce() -> Result<(), String>) -> Result<(u64, u64, u64), String> {
    let (z0, r0, m0) = k2::priv_counts();
    f()?;
    let (z1, r1, m1) = k2::priv_counts();
    Ok((z1 - z0, r1 - r0, m1 - m0))
}

/// Gate mode: Fresh twice is a reuse, Seeded never, Stored past 6 uses; an
/// all-zero draw counts `zero`. Off gate mode no counter moves.
fn secret_counters() -> Result<(), String> {
    let v = m::sample_b(4097, 21);
    let up = |o: Origin| dev(SecretBuf::upload_fresh(&v, o), "upload").map(drop);
    let g = gate() as u64;
    let d = priv_delta(|| up(Origin::Fresh))?;
    ensure(d == (0, 0, 0), || format!("first Fresh: {d:?}"))?;
    let d = priv_delta(|| up(Origin::Fresh))?;
    ensure(d == (0, g, 0), || format!("second Fresh: {d:?}"))?;
    let d = priv_delta(|| {
        up(Origin::Seeded)?;
        up(Origin::Seeded)
    })?;
    ensure(d == (0, 0, 0), || format!("Seeded twice: {d:?}"))?;
    let w = m::sample_b(4097, 22);
    for i in 1..=7u64 {
        let d = priv_delta(|| dev(SecretBuf::upload_fresh(&w, Origin::Stored), "stored").map(drop))?;
        let want = if i == 7 { g } else { 0 };
        ensure(d == (0, want, 0), || format!("Stored use {i}: {d:?}"))?;
    }
    let zeros = vec![B::from(0u64); 64];
    let d = priv_delta(|| dev(SecretBuf::upload_fresh(&zeros, Origin::Seeded), "zeros").map(drop))?;
    ensure(d == (g, 0, 0), || format!("all-zero: {d:?}"))
}

fn secret_check() -> Result<(), String> {
    let v = m::sample_e(1000, 23);
    let s = dev(SecretBuf::upload_fresh(&v, Origin::Fresh), "upload")?;
    if !gate() {
        return ensure(matches!(s.check_against_host(), Err(DevErr::Shape(_))), || "no gate: not Shape".into());
    }
    ensure(dev(s.check_against_host(), "check")?, || "intact buffer refused".into())?;
    let d = priv_delta(|| {
        let flip = [0x01u8];
        dev(k2::h2d_bytes_by(s.as_dev().ptr() as *mut c_void, &flip, false, "flip"), "flip")?;
        ensure(!dev(s.check_against_host(), "check")?, || "flipped byte passed".into())
    })?;
    ensure(d == (0, 0, 1), || format!("flip: {d:?}"))?;
    let a = SecretBuf::adopt(dev(DevBuf::upload(&v, Class::Work), "work")?);
    ensure(matches!(a.check_against_host(), Err(DevErr::Shape(_))), || "Derived has no host draw".into())
}

/// A view kept past its SecretBuf counts `mismatched`; gate mode poisons the
/// released block with 0xA5 and holds it until the quarantine drains.
fn secret_view_poison() -> Result<(), String> {
    let n = 4096;
    let v = m::sample_u64(n, 24);
    let s = dev(SecretBuf::upload_fresh(&v, Origin::Fresh), "upload")?;
    let view = s.view();
    let p = view.ptr() as usize;
    let d = priv_delta(|| {
        drop(s);
        Ok(())
    })?;
    ensure(d == (0, 0, 1), || format!("view outlived: {d:?}"))?;
    drop(view);
    if gate() {
        ensure(k2::quarantine_bytes() >= n * 8, || "not quarantined".into())?;
        let mut back = vec![0u8; n * 8];
        dev(k2::d2h_bytes_by(&mut back, p as *const c_void, false, "poison"), "read poison")?;
        ensure(back.iter().all(|&b| b == 0xA5), || "released block is not 0xA5".into())?;
        k2::drain_quarantine();
    }
    ensure(k2::quarantine_bytes() == 0, || "quarantine not empty".into())
}

fn worker_drop_deferred() -> Result<(), String> {
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    let base = k2::in_use_bytes();
    let v = dev(DevBuf::<u64>::upload(&[1, 2, 3], Class::Work), "upload")?.view();
    let v2 = v.clone();
    ensure(k2::in_use_bytes() == base + 24, || "in_use after upload".into())?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
    pool.install(move || drop(v));
    ensure(k2::deferred_len() == 0, || "a live clone was deferred".into())?;
    pool.install(move || drop(v2));
    ensure(k2::deferred_len() == 1, || format!("deferred_len={}", k2::deferred_len()))?;
    ensure(k2::in_use_bytes() == base + 24, || "freed on the worker".into())?;
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    ensure(k2::deferred_len() == 0, || "owner did not drain".into())?;
    ensure(k2::in_use_bytes() == base, || "owner did not free".into())
}

fn worker_drop_matrix() -> Result<(), String> {
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    let g = crate::gpu_ntt::GpuMatrix::register(&[5u64, 6, 7]).ok_or("register")?;
    let v = crate::gpu1to1::mirror::from_matrix(std::sync::Arc::new(g));
    ensure(v.class() == Class::Persist && v.len() == 3, || "matrix view shape".into())?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
    pool.install(move || drop(v));
    ensure(k2::deferred_len() == 1, || format!("deferred_len={}", k2::deferred_len()))?;
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    ensure(k2::deferred_len() == 0, || "owner did not drain".into())?;
    pin_call_passes()
}

fn copy_stream() -> Result<(), String> {
    let c = Stream::copy();
    ensure(!c.is_main(), || "copy stream is stream 0".into())?;
    ensure(Stream::copy().raw() == c.raw(), || "copy stream not reused".into())?;
    dev(c.wait_for(Stream::main()), "wait_for")?;
    dev(Stream::main().wait_for(c), "wait_for back")?;
    dev(c.sync(), "sync")?;
    dev(Stream::main().sync(), "sync main")
}

use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::mirror;

/// Runs `f` with K2 on, inside a mirror scope, so its entries go at the end.
fn with_k2(on: bool, f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    let mut out = Err("not run".to_string());
    flags::with(Wp::K2, on, || {
        let s = mirror::scope("k2-gk");
        out = f();
        drop(s);
    });
    out
}

fn mirror_fp() -> Result<(), String> {
    for n in [1usize, 7, 64, 4095, (1 << 20) + 3] {
        let b = m::sample_b(n, 31 + n as u64);
        let pin = crate::sumcheck_ext::resident_fingerprint(&b);
        ensure(mirror::fingerprint(&b) == pin, || format!("B n={n}: fingerprint != resident_fingerprint"))?;
        let u: Vec<u64> = b.iter().map(|x| m::limb(*x)).collect();
        ensure(mirror::fingerprint(&u) == pin, || format!("u64 n={n}: not the B fingerprint"))?;
        let i: Vec<i64> = u.iter().map(|&x| x as i64).collect();
        ensure(mirror::fingerprint(&i) == pin, || format!("i64 n={n}: not the B fingerprint"))?;
        let mut e = m::sample_e(n, 41 + n as u64);
        let f0 = mirror::fingerprint(&e);
        e[0].c1 += B::from(1u64);
        ensure(mirror::fingerprint(&e) != f0, || format!("E n={n}: c1 not in the fingerprint"))?;
    }
    Ok(())
}

fn mirror_publish_lookup() -> Result<(), String> {
    let v = m::sample_b(4096, 51);
    with_k2(false, || {
        mirror::publish(&v, dev(DevBuf::upload(&v, Class::Persist), "upload")?);
        ensure(mirror::lookup(&v).is_none(), || "K2 off: lookup hit".into())
    })?;
    with_k2(true, || {
        let (h0, n0) = (mirror::bytes_held(), mirror::entries());
        mirror::publish(&v, dev(DevBuf::upload(&v, Class::Persist), "upload")?);
        ensure(mirror::bytes_held() == h0 + 4096 * 8 && mirror::entries() == n0 + 1, || "held bytes".into())?;
        let hit = mirror::lookup(&v).ok_or("no hit")?;
        ensure(hit.class() == Class::Persist && hit.len() == 4096, || "hit shape".into())?;
        let mut back = vec![0u8; 4096 * 8];
        dev(k2::d2h_bytes_by(&mut back, hit.ptr() as *const c_void, false, "t"), "dl")?;
        ensure(back == <B as m::ModelLayout>::model_bytes(&v), || "hit bytes".into())?;
        let w = v.clone();
        ensure(mirror::lookup(&w).is_none(), || "a copy at another address hit".into())
    })
}

fn mirror_secret_refused() -> Result<(), String> {
    let v = m::sample_b(100, 52);
    with_k2(true, || {
        let n0 = mirror::entries();
        let d = priv_delta(|| {
            mirror::publish(&v, dev(DevBuf::upload(&v, Class::Secret), "upload")?);
            Ok(())
        })?;
        ensure(d == (0, 0, 1), || format!("secret publish: {d:?}"))?;
        ensure(mirror::entries() == n0 && mirror::lookup(&v).is_none(), || "secret entry stored".into())
    })
}

/// Index 1 of 4096 is not sampled, so its change keeps the fingerprint.
fn mirror_address_reuse() -> Result<(), String> {
    let mut v = m::sample_b(4096, 53);
    with_k2(true, || {
        mirror::publish(&v, dev(DevBuf::upload(&v, Class::Work), "upload")?);
        let fp = mirror::fingerprint(&v);
        v[1] += B::from(1u64);
        ensure(mirror::fingerprint(&v) == fp, || "index 1 is sampled".into())?;
        let s0 = mirror::stale_count();
        // Same address, length and samples, other bytes: a miss in both modes.
        ensure(mirror::lookup(&v).is_none(), || "a changed vector with equal samples hit".into())?;
        ensure(mirror::stale_count() == s0, || "a miss counted stale".into())?;
        let up = dev(mirror::view_or_upload(&v), "view_or_upload")?;
        let mut back = vec![0u8; 4096 * 8];
        dev(k2::d2h_bytes_by(&mut back, up.ptr() as *const c_void, false, "t"), "dl")?;
        ensure(back == <B as m::ModelLayout>::model_bytes(&v), || "view_or_upload served old bytes".into())?;
        drop(up);
        // A twin that publishes a wrong device copy: only gate mode sees it.
        let mut w = v.clone();
        w[7] += B::from(1u64);
        mirror::publish(&v, dev(DevBuf::upload(&w, Class::Work), "upload")?);
        if gate() {
            ensure(mirror::lookup(&v).is_none(), || "gate: a wrong copy was served".into())?;
            ensure(mirror::stale_count() == s0 + 1, || "stale not counted".into())?;
            mirror::publish(&v, dev(DevBuf::upload(&w, Class::Work), "upload")?);
            let r = mirror::view_or_upload(&v);
            ensure(matches!(r, Err(DevErr::Shape("stale mirror"))), || "view_or_upload: no stale error".into())?;
        } else {
            ensure(mirror::lookup(&v).is_some(), || "no gate: an equal key must hit".into())?;
        }
        v[64] += B::from(1u64);
        ensure(mirror::lookup(&v).is_none(), || "a sampled change still hit".into())
    })
}

fn mirror_int_keys() -> Result<(), String> {
    let u = m::sample_u64(5000, 54);
    let i = m::sample_i64(5000, 55);
    with_k2(true, || {
        mirror::publish(&u, dev(DevBuf::upload(&u, Class::Persist), "u")?);
        mirror::publish(&i, dev(DevBuf::upload(&i, Class::Persist), "i")?);
        ensure(mirror::lookup(&u).is_some() && mirror::lookup(&i).is_some(), || "int key miss".into())?;
        // SAFETY: same address and length, another element type: must miss.
        let as_b: &[B] = unsafe { std::slice::from_raw_parts(u.as_ptr() as *const B, u.len()) };
        ensure(mirror::lookup(as_b).is_none(), || "type not in the key".into())
    })
}

fn mirror_lru() -> Result<(), String> {
    let (a, b, c) = (m::sample_b(1 << 17, 61), m::sample_b(1 << 17, 62), m::sample_b(1 << 17, 63));
    with_k2(true, || {
        let e0 = mirror::entries();
        for x in [&a, &b, &c] {
            mirror::publish(x, dev(DevBuf::upload(x, Class::Work), "upload")?);
        }
        ensure(mirror::lookup(&a).is_some(), || "a".into())?;
        let held = mirror::lookup(&b).ok_or("b")?;
        let _ = mirror::lookup(&a);
        let freed = mirror::evict_lru(1);
        ensure(freed == (1 << 17) * 8, || format!("freed {freed}"))?;
        ensure(mirror::lookup(&c).is_none(), || "LRU c not evicted first".into())?;
        ensure(mirror::lookup(&a).is_some(), || "a evicted before c".into())?;
        let _ = mirror::evict_lru(usize::MAX);
        ensure(mirror::lookup(&b).is_some(), || "a held view was evicted".into())?;
        ensure(mirror::lookup(&a).is_none() && mirror::entries() == e0 + 1, || "unheld a kept".into())?;
        drop(held);
        Ok(())
    })
}

fn mirror_scopes() -> Result<(), String> {
    let (x, y, z) = (m::sample_b(300, 71), m::sample_b(300, 72), m::sample_b(300, 73));
    with_k2(true, || {
        let s1 = mirror::scope("outer");
        mirror::publish(&x, dev(DevBuf::upload(&x, Class::Work), "x")?);
        let s2 = mirror::scope("inner");
        mirror::publish(&y, dev(DevBuf::upload(&y, Class::Work), "y")?);
        drop(s2);
        ensure(mirror::lookup(&y).is_none() && mirror::lookup(&x).is_some(), || "inner scope".into())?;
        drop(s1);
        ensure(mirror::lookup(&x).is_none(), || "outer scope".into())?;
        mirror::publish(&z, dev(DevBuf::upload(&z, Class::Work), "z")?);
        mirror::forget(&z);
        ensure(mirror::lookup(&z).is_none(), || "forget".into())
    })
}

fn mirror_view_or_upload() -> Result<(), String> {
    let v = m::sample_e(777, 81);
    with_k2(true, || {
        let n0 = mirror::entries();
        let a = dev(mirror::view_or_upload(&v), "first")?;
        ensure(mirror::entries() == n0 + 1 && a.class() == Class::Work, || "not published".into())?;
        let b = dev(mirror::view_or_upload(&v), "second")?;
        ensure(a.ptr() == b.ptr(), || "second call uploaded again".into())
    })?;
    with_k2(false, || {
        let a = dev(mirror::view_or_upload(&v), "off")?;
        ensure(a.len() == 777 && mirror::lookup(&v).is_none(), || "K2 off published".into())
    })
}

/// Owner ends: `forget_any` drops `B` and `E` entries, not others; a
/// `LigeroProverState` drop forgets its message entry; a K5 commit that keeps
/// its own device copy leaves no miss entry; a `view_or_upload` miss inside a
/// scope dies at its end; with K2 off a scope is inert.
fn mirror_owner_ends() -> Result<(), String> {
    use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
    let (x, y, z) = (m::sample_b(500, 101), m::sample_e(300, 102), m::sample_u64(200, 103));
    with_k2(true, || {
        mirror::publish(&x, dev(DevBuf::upload(&x, Class::Work), "x")?);
        mirror::publish(&y, dev(DevBuf::upload(&y, Class::Work), "y")?);
        mirror::publish(&z, dev(DevBuf::upload(&z, Class::Work), "z")?);
        mirror::forget_any(&x);
        mirror::forget_any(&y);
        mirror::forget_any(&z);
        ensure(mirror::lookup(&x).is_none(), || "forget_any kept a B entry".into())?;
        ensure(mirror::lookup(&y).is_none(), || "forget_any kept an E entry".into())?;
        ensure(mirror::lookup(&z).is_some(), || "forget_any dropped a u64 entry".into())?;
        let nv = 10;
        let (st, _) = MultilinearPcs::<B>::commit_owned(&LigeroPcs { queries: 40 }, m::sample_b(1 << nv, 104), nv);
        let (n0, b0) = (mirror::entries(), mirror::bytes_held());
        let held = dev(mirror::view_or_upload(st.msg()), "state msg")?;
        ensure(mirror::entries() == n0 + 1 && mirror::lookup(st.msg()).is_some(), || "msg not published".into())?;
        drop(st);
        ensure(mirror::entries() == n0 && mirror::bytes_held() == b0, || "state drop kept its entry".into())?;
        drop(held);
        let (k5m, k5n) = (m::sample_b(1 << 10, 106), m::sample_b(1 << 10, 107));
        let n1 = mirror::entries();
        drop(dev(crate::gpu1to1::k5::commit(&k5m, &[], 0, 32, 32, 64, true), "k5 commit")?);
        drop(dev(crate::gpu1to1::k5::commit_many(&[&k5n], &[Vec::new()], 0, 32, 32, 64), "k5 commit_many")?);
        ensure(mirror::entries() == n1, || "a K5 commit kept its miss entry".into())?;
        drop(dev(crate::gpu1to1::k5::commit(&k5m, &[], 0, 32, 32, 64, false), "k5 commit, no state copy")?);
        ensure(mirror::lookup(&k5m).is_some(), || "unregistered K5 commit dropped the opens' entry".into())?;
        mirror::forget(&k5m);
        let w = m::sample_b(700, 105);
        let s = mirror::scope("owner");
        let v = dev(mirror::view_or_upload(&w), "miss in scope")?;
        ensure(mirror::lookup(&w).is_some(), || "miss not published".into())?;
        drop(s);
        drop(v);
        ensure(mirror::lookup(&w).is_none(), || "scope end kept a miss".into())
    })?;
    with_k2(false, || {
        let s = mirror::scope("off");
        let r = ensure(mirror::current_scope() == 0, || "K2 off: scope pushed an id".into());
        drop(s);
        r
    })
}

/// An inner (cast-site) scope inside outer ones drops only its own
/// entries; a `forget` or end of an entry already gone is a no-op; a scope on
/// a rayon worker is inert; a scope dropped on a worker ends with no CUDA call
/// there (its frees defer) and leaves the owner's scope stack right.
fn mirror_scope_threads() -> Result<(), String> {
    use rayon::prelude::*;
    let (a, b, c) = (m::sample_b(400, 111), m::sample_b(400, 112), m::sample_b(400, 113));
    with_k2(true, || {
        let outer = mirror::scope("outer");
        let oid = mirror::current_scope();
        mirror::publish(&c, dev(DevBuf::upload(&c, Class::Work), "c")?);
        let inner = mirror::scope("cast-site");
        mirror::publish(&a, dev(DevBuf::upload(&a, Class::Work), "a")?);
        drop(inner);
        ensure(mirror::lookup(&a).is_none() && mirror::lookup(&c).is_some(), || "inner end".into())?;
        mirror::forget(&a);
        ensure(mirror::current_scope() == oid && oid != 0, || "stack after inner end".into())?;
        let ids: Vec<u64> = (0..8u32)
            .into_par_iter()
            .map(|_| {
                // K2 forced on here too: only `on_worker` keeps the scope inert.
                let mut id = u64::MAX;
                flags::with(Wp::K2, true, || {
                    let s = mirror::scope("worker");
                    id = mirror::current_scope();
                    drop(s);
                });
                id
            })
            .collect();
        ensure(ids.iter().all(|&i| i == 0), || format!("worker scope ids {ids:?}"))?;
        ensure(mirror::current_scope() == oid, || "a worker scope moved the owner stack".into())?;
        let moved = mirror::scope("moved");
        let mid = mirror::current_scope();
        mirror::publish(&b, dev(DevBuf::upload(&b, Class::Work), "b")?);
        let d0 = k2::deferred_len();
        rayon::scope(|s| s.spawn(move |_| drop(moved)));
        ensure(k2::deferred_len() > d0, || "worker scope end freed on the worker".into())?;
        ensure(mirror::lookup(&b).is_none(), || "worker scope end kept b".into())?;
        ensure(mirror::current_scope() == oid && mid != oid, || "stack after a worker end".into())?;
        mirror::forget(&c);
        mirror::forget(&c);
        drop(outer);
        ensure(mirror::lookup(&c).is_none() && mirror::current_scope() != oid, || "outer end".into())
    })
}

/// With a 64 MiB cap: an alloc past it evicts an unheld view first, then
/// gives `OverCap`. Without a cap set: an alloc under the cap evicts nothing.
fn cap_pressure() -> Result<(), String> {
    let mib = 1usize << 20;
    with_k2(true, || {
        if flags::arena_max_bytes() != Some(64 * mib) {
            let e = mirror::entries();
            let x = m::sample_b(1000, 91);
            mirror::publish(&x, dev(DevBuf::upload(&x, Class::Work), "x")?);
            let _b = dev(k2::alloc(mib, Class::Work), "alloc")?;
            return ensure(mirror::entries() == e + 1, || "evicted under the cap".into());
        }
        ensure(k2::in_use_bytes() < 8 * mib, || format!("in_use {} at start", k2::in_use_bytes()))?;
        let (p, q) = (m::sample_u64(3 * mib, 92), m::sample_u64(3 * mib, 93));
        mirror::publish(&p, dev(DevBuf::upload(&p, Class::Work), "p")?);
        mirror::publish(&q, dev(DevBuf::upload(&q, Class::Work), "q")?);
        let held = mirror::lookup(&q).ok_or("q")?;
        let big = dev(k2::alloc(30 * mib, Class::Work), "alloc 30 MiB under pressure")?;
        ensure(mirror::lookup(&p).is_none(), || "p not evicted".into())?;
        ensure(mirror::lookup(&q).is_some(), || "held q evicted".into())?;
        match k2::alloc(40 * mib, Class::Work) {
            Err(DevErr::OverCap { cap, .. }) => ensure(cap == 64 * mib, || "cap value".into())?,
            other => return Err(format!("expected OverCap, got {:?}", other.map(|b| b.bytes()))),
        }
        drop((big, held));
        Ok(())
    })
}

fn free_vram() -> Result<usize, String> {
    let mut f = 0usize;
    // SAFETY: `f` is a valid out pointer.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_mem_free(&mut f) };
    ensure(rc == 0, || format!("mem_free rc={rc}"))?;
    Ok(f)
}

/// With 128 MiB of free VRAM over the reserve, a 256 MiB alloc evicts
/// an unheld 256 MiB view first; with none, it is `OverCap` and allocates nothing.
fn registry_bound() -> Result<(), String> {
    let mib = 1usize << 20;
    with_k2(true, || {
        k2::trim_pool();
        let _ = mirror::evict_lru(usize::MAX);
        let b = k2::bound_cap().ok_or("no bound")?;
        let want = (k2::in_use_bytes() + free_vram()?).saturating_sub(k2::VRAM_RESERVE).min(k2::cap_bytes());
        ensure(b.abs_diff(want) <= 256 * mib, || format!("bound {b} != min(cap, in_use + free - 8 GiB) {want}"))?;
        if flags::arena_max_bytes().is_some() {
            return ensure(b <= k2::cap_bytes(), || "bound over the cap".into());
        }
        let x = m::sample_u64(32 * mib, 95);
        mirror::publish(&x, dev(DevBuf::upload(&x, Class::Work), "x")?);
        let c0 = k2::arena_counts();
        let r = (|| -> Result<(), String> {
            k2::TEST_RESERVE.store(free_vram()? - 128 * mib, std::sync::atomic::Ordering::Relaxed);
            let big = dev(k2::alloc(256 * mib, Class::Work), "alloc 256 MiB at the bound")?;
            ensure(!mirror::peek(&x), || "unheld view not evicted".into())?;
            ensure(k2::arena_counts().0 == c0.0 + 1, || "evicted count".into())?;
            let used = k2::in_use_bytes();
            k2::TEST_RESERVE.store(free_vram()? + (1 << 30), std::sync::atomic::Ordering::Relaxed);
            let r = k2::alloc(mib, Class::Work);
            ensure(matches!(r, Err(DevErr::OverCap { .. })), || format!("expected OverCap, got {:?}", r.map(|b| b.bytes())))?;
            ensure(k2::in_use_bytes() == used && k2::arena_counts().1 == c0.1 + 1, || "OverCap allocated".into())?;
            drop(big);
            Ok(())
        })();
        k2::TEST_RESERVE.store(0, std::sync::atomic::Ordering::Relaxed);
        r
    })
}

fn pool_class_map() -> Result<(), String> {
    let mut x = m::Mix(17);
    let mut sizes: Vec<usize> = vec![0, 1, 65535, 65536, 65537, 81920, 81921, 1 << 30, (1 << 40) + 1];
    sizes.extend((0..5000).map(|_| (x.next() % (1u64 << 38)) as usize));
    for b in sizes {
        let (d, w) = (k2::pool_class_size(b), m::class_size_model(b));
        ensure(d == w, || format!("bytes={b}: device class {d:?} != model {w:?}"))?;
    }
    Ok(())
}

/// A sequence of allocs and drops with K2 on: hits, free bytes and classes
/// equal the model's; every block holds its whole request.
fn pool_reuse() -> Result<(), String> {
    with_k2(true, || {
        k2::trim_pool();
        let mut model = m::PoolModel::new(k2::POOL_FREE_MAX);
        let (h0, f0) = (k2::pool_hits(), k2::pool_free_bytes());
        ensure(f0 == 0, || "free list not empty after trim".into())?;
        let sizes = [10usize, 65536, 100_000, 3 << 20, 100_001, 7, (3 << 20) - 1];
        for round in 0..3 {
            let mut held = Vec::new();
            for &b in &sizes {
                let blk = dev(k2::alloc(b, Class::Work), "alloc")?;
                let c = model.alloc(b);
                ensure(blk.held_bytes() == c && blk.bytes() == b, || format!("round {round} b={b}: class"))?;
                let n = b / 8;
                if n > 0 {
                    let v = m::sample_u64(n, b as u64);
                    let mut bytes = vec![0u8; n * 8];
                    <u64 as DevElem>::pack(&v, &mut bytes);
                    dev(k2::h2d_bytes_by(blk.ptr(), &bytes, false, "t"), "h2d")?;
                    let mut back = vec![0u8; n * 8];
                    dev(k2::d2h_bytes_by(&mut back, blk.ptr() as *const c_void, false, "t"), "d2h")?;
                    ensure(back == bytes, || format!("b={b}: bytes"))?;
                }
                held.push((blk, c));
            }
            for (blk, c) in held {
                drop(blk);
                model.drop_block(c);
            }
            let (hits, free) = (k2::pool_hits() - h0, k2::pool_free_bytes());
            ensure(hits == model.hits && free == model.free_bytes, || {
                format!("round {round}: hits {hits} free {free}, model {} {}", model.hits, model.free_bytes)
            })?;
        }
        let freed = k2::pool_trim_for_tests();
        ensure(freed == model.trim() && k2::pool_free_bytes() == 0, || "trim".into())
    })
}

/// Free bytes stop at `POOL_FREE_MAX`; a Secret block never enters the pool.
fn pool_free_cap() -> Result<(), String> {
    let gib = 1usize << 30;
    with_k2(true, || {
        k2::trim_pool();
        let s = dev(DevBuf::<u64>::alloc(1000, Class::Secret), "secret")?;
        ensure(s.class() == Class::Secret, || "class".into())?;
        drop(s);
        ensure(k2::pool_free_bytes() == 0, || "a Secret block was pooled".into())?;
        let a = SecretBuf::adopt(dev(DevBuf::<u64>::alloc(1000, Class::Work), "work")?);
        drop(a);
        ensure(k2::pool_free_bytes() == 0, || "an adopted Secret block was pooled".into())?;
        if k2::cap_bytes() < 4 * gib {
            let r = k2::alloc(3 * gib, Class::Work).map(|b| b.bytes());
            return ensure(matches!(r, Err(DevErr::OverCap { .. })), || format!("small cap: got {r:?}"));
        }
        let x = dev(k2::alloc(3 * gib / 2, Class::Work), "1.5 GiB")?;
        let y = dev(k2::alloc(3 * gib / 2, Class::Persist), "1.5 GiB b")?;
        ensure(x.held_bytes() == 3 * gib / 2, || "class of 1.5 GiB".into())?;
        drop(x);
        drop(y);
        ensure(k2::pool_free_bytes() == 3 * gib / 2, || format!("free {}", k2::pool_free_bytes()))?;
        k2::trim_pool();
        ensure(k2::pool_free_bytes() == 0, || "trim".into())
    })
}

/// The planted over-cap sequence of `model::k2` at a cap of
/// in_use + 64 MiB. After each step the live views and each alloc result
/// equal the model's; the counters give the order.
fn planted_pressure() -> Result<(), String> {
    let mib = 1usize << 20;
    let mut model = m::PressureModel::new(64 * mib, k2::POOL_FREE_MAX);
    let want = m::planted_sequence(&mut model);
    let words = |b: usize| b / 8;
    let (a, b, c) = (m::sample_u64(words(8 * mib), 1), m::sample_u64(words(8 * mib), 2), m::sample_u64(words(8 * mib), 3));
    with_k2(true, || {
        k2::trim_pool();
        let _ = mirror::evict_lru(usize::MAX);
        let base = k2::in_use_bytes();
        let c0 = k2::arena_counts();
        k2::TEST_CAP.store(base + 64 * mib, std::sync::atomic::Ordering::Relaxed);
        let r = (|| -> Result<(), String> {
            let mut got: Vec<(&'static str, bool, Vec<&'static str>)> = Vec::new();
            let publish = |v: &[u64]| DevBuf::upload(v, Class::Work).map(|d| mirror::publish(v, d)).is_ok();
            let ok = publish(&a) && publish(&b) && publish(&c);
            let present = || {
                let mut p: Vec<&'static str> = Vec::new();
                for (n, v) in [("A", &a), ("B", &b), ("C", &c)] {
                    if mirror::peek(v) {
                        p.push(n);
                    }
                }
                p.sort_unstable();
                p
            };
            got.push(("publish A B C", ok, present()));
            let held = mirror::lookup(&b).ok_or("B")?;
            let _ = mirror::lookup(&a);
            let mut xs = Vec::new();
            for (label, bytes) in [("X1 16 MiB", 16 * mib), ("X2 16 MiB", 16 * mib), ("X3 16 MiB", 16 * mib), ("X4 8 MiB", 8 * mib)] {
                let r = k2::alloc(bytes, Class::Work);
                let ok = r.is_ok();
                if let Ok(x) = r {
                    xs.push(x);
                }
                got.push((label, ok, present()));
            }
            let r = k2::alloc(mib, Class::Work);
            ensure(matches!(r, Err(DevErr::OverCap { .. })) || r.is_ok(), || "X5: not OverCap".into())?;
            got.push(("X5 1 MiB", r.is_ok(), present()));
            drop(r);
            drop(xs.remove(0));
            for (label, bytes) in [("drop X1, X6 12 MiB", 12 * mib), ("X7 4 MiB", 4 * mib)] {
                let r = k2::alloc(bytes, Class::Work);
                got.push((label, r.is_ok(), present()));
                if let Ok(x) = r {
                    xs.push(x);
                }
            }
            for (w, g) in want.iter().zip(&got) {
                ensure(w == g, || format!("step '{}': device {:?} != model {:?}", w.0, (g.1, &g.2), (w.1, &w.2)))?;
            }
            ensure(want.len() == got.len(), || "step count".into())?;
            let used = k2::in_use_bytes() - base;
            ensure(used == model.in_use, || format!("in_use {used} != model {}", model.in_use))?;
            let c1 = k2::arena_counts();
            let d = (c1.0 - c0.0, c1.1 - c0.1);
            ensure(d == (2, 1), || format!("(evicted, overcap) {d:?}"))?;
            let mut bb = vec![0u8; b.len() * 8];
            dev(k2::d2h_bytes_by(&mut bb, held.ptr() as *const c_void, false, "B"), "B dl")?;
            ensure(bb == <u64 as m::ModelLayout>::model_bytes(&b), || "held B bytes".into())?;
            drop((held, xs));
            Ok(())
        })();
        k2::TEST_CAP.store(0, std::sync::atomic::Ordering::Relaxed);
        r
    })
}

fn huge_alloc() -> Result<(), String> {
    let base = k2::in_use_bytes();
    match DevBuf::<u64>::alloc(1 << 47, Class::Work) {
        Err(DevErr::Alloc { bytes, rc }) => {
            ensure(bytes == 1 << 50 && rc != 0, || format!("bytes={bytes} rc={rc}"))?;
        }
        Err(e) => return Err(format!("wrong error {e:?}")),
        Ok(_) => return Err("1 PiB alloc passed".into()),
    }
    ensure(k2::in_use_bytes() == base, || "in_use moved".into())?;
    pin_call_passes()
}

fn overflow_shape() -> Result<(), String> {
    ensure(matches!(DevBuf::<E>::alloc(usize::MAX, Class::Work), Err(DevErr::Shape(_))), || "no Shape".into())
}

fn alloc_on_worker() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
    let r = pool.install(|| k2::alloc(64, Class::Work).map(|_| ()));
    ensure(matches!(r, Err(DevErr::Shape(_))), || format!("got {r:?}"))
}

#[cfg(feature = "gk_test")]
fn force(step: i32) {
    // SAFETY: a test setter of a static in k2_arena.cu.
    unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(step) };
}

#[cfg(feature = "gk_test")]
fn forced_each_step() -> Result<(), String> {
    let base = k2::in_use_bytes();
    let v = m::sample_b(4099, 5);
    let steps: [(i32, &str); 5] = [(1, "malloc"), (2, "h2d"), (3, "d2h"), (4, "memset"), (6, "event")];
    for (step, what) in steps {
        let held = dev(DevBuf::upload(&v, Class::Work), "pre-upload")?;
        force(step);
        let r: Result<(), DevErr> = match step {
            1 => DevBuf::<B>::alloc(10, Class::Work).map(|_| ()),
            2 => DevBuf::upload(&v, Class::Secret).map(|_| ()),
            3 => held.download().map(|_| ()),
            4 => DevBuf::<u64>::zeroed(10, Class::Work).map(|_| ()),
            _ => Stream::copy().wait_for(Stream::main()),
        };
        force(0);
        let ok = match (step, r) {
            (1, Err(DevErr::Alloc { .. })) => true,
            (_, Err(DevErr::Cuda { .. })) => step != 1,
            _ => false,
        };
        ensure(ok, || format!("{what}: no error of the right kind"))?;
        ensure(dev(held.download(), "post")? == v, || format!("{what}: held buffer changed"))?;
        drop(held);
        ensure(k2::in_use_bytes() == base, || format!("{what}: leak, in_use moved"))?;
        pin_call_passes().map_err(|e| format!("{what}: {e}"))?;
    }
    // A failed scrub of a Secret block still frees it and counts mismatched.
    let s = dev(DevBuf::upload(&v, Class::Secret), "secret")?;
    let d = priv_delta(|| {
        force(4);
        drop(s);
        force(0);
        Ok(())
    })?;
    ensure(d == (0, 0, 1), || format!("secret drop with a failed memset: {d:?}"))?;
    ensure(k2::in_use_bytes() == base, || "secret drop with a failed memset: not freed".into())?;
    pin_call_passes()
}

#[cfg(not(feature = "gk_test"))]
fn forced_each_step() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

fn counters() -> Result<(), String> {
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    let base = k2::in_use_bytes();
    let b = dev(k2::alloc(1 << 20, Class::Persist), "alloc")?;
    ensure(b.bytes() == 1 << 20 && b.class() == Class::Persist, || "block shape".into())?;
    ensure(k2::in_use_bytes() == base + (1 << 20), || "in_use".into())?;
    ensure(k2::peak_bytes() >= base + (1 << 20), || "peak".into())?;
    let id = b.id();
    drop(b);
    let b2 = dev(k2::alloc(8, Class::Work), "alloc2")?;
    ensure(b2.id() > id, || "ids not increasing".into())?;
    drop(b2);
    ensure(k2::in_use_bytes() == base, || "in_use after drop".into())
}

fn cap() -> Result<(), String> {
    let c = k2::cap_bytes();
    match crate::gpu1to1::flags::arena_max_bytes() {
        Some(x) => ensure(c == x, || format!("cap {c} != ZKML_ARENA_MAX_BYTES {x}")),
        None => ensure(c > (1 << 30), || format!("cap {c} is not 0.90 x VRAM")),
    }
}

fn classes_views() -> Result<(), String> {
    let v = m::sample_b(33, 9);
    for class in [Class::Work, Class::Persist, Class::Secret] {
        let view = dev(DevBuf::upload(&v, class), "upload")?.view();
        ensure(view.class() == class && view.len() == 33 && view.owns_storage(), || format!("{class:?} view"))?;
    }
    let s1 = dev(SecretBuf::upload_fresh(&v, Origin::Fresh), "fresh")?;
    let s2 = dev(SecretBuf::upload_fresh(&v, Origin::Seeded), "seeded")?;
    ensure(s2.generation() > s1.generation(), || "generation".into())?;
    ensure(s1.origin() == Origin::Fresh && s2.origin() == Origin::Seeded, || "origin".into())?;
    let sv = s1.view();
    ensure(sv.class() == Class::Secret && !sv.owns_storage() && sv.ptr() == s1.as_dev().ptr(), || "secret view".into())?;
    drop(sv);
    let a = SecretBuf::adopt(dev(DevBuf::upload(&v, Class::Work), "work")?);
    ensure(a.origin() == Origin::Derived && a.as_dev().class() == Class::Secret, || "adopt".into())?;
    ensure(a.generation() > s2.generation(), || "adopt generation".into())?;
    ensure(dev(a.as_dev().download(), "dl")? == v, || "adopt bytes".into())?;
    Ok(())
}

use crate::gpu1to1::edges::k2 as ek;
use std::sync::atomic::Ordering::Relaxed;

macro_rules! by_elem {
    ($e:expr, $f:ident, $($a:expr),*) => {
        match $e {
            ek::ElemTy::B => $f::<B>($($a),*),
            ek::ElemTy::E => $f::<E>($($a),*),
            ek::ElemTy::S => $f::<crate::gpu1to1::core::S>($($a),*),
            ek::ElemTy::U64 => $f::<u64>($($a),*),
            ek::ElemTy::U32 => $f::<u32>($($a),*),
            ek::ElemTy::I64 => $f::<i64>($($a),*),
            ek::ElemTy::U8 => $f::<u8>($($a),*),
            ek::ElemTy::Digest => $f::<crate::gpu1to1::core::Digest>($($a),*),
        }
    };
}

fn cls(c: ek::ClassTy) -> Class {
    match c {
        ek::ClassTy::Work => Class::Work,
        ek::ClassTy::Persist => Class::Persist,
        ek::ClassTy::Secret => Class::Secret,
    }
}

/// A clean start for a pressure case: no pooled, mirrored or deferred block.
fn clean() -> Result<usize, String> {
    k2::drain_quarantine();
    k2::trim_pool();
    let _ = mirror::evict_lru(usize::MAX);
    let _ = dev(k2::alloc(0, Class::Work), "drain")?;
    Ok(k2::in_use_bytes())
}

/// Round trip == the `edges::k2` host bytes; K2 on and over the bound:
/// `OverCap`.
fn l15_rt<T: DevElem + PartialEq>(host: &[u8], len: usize, class: Class) -> Result<(), String> {
    let v = T::unpack(host);
    ensure(v.len() == len, || "unpack length".into())?;
    let base = if k2::k2_on() { clean()? } else { k2::in_use_bytes() };
    let pooled = k2::k2_on() && matches!(class, Class::Work | Class::Persist);
    let held = if pooled { k2::pool_class_size(host.len()).unwrap_or(host.len()) } else { host.len() };
    let over = k2::k2_on() && k2::bound_cap().is_some_and(|c| base + held > c);
    let r = DevBuf::upload(&v, class);
    if over {
        return ensure(matches!(r, Err(DevErr::OverCap { .. })), || format!("held {held} over the bound: not OverCap"));
    }
    let d = dev(r, "upload")?;
    ensure(d.len() == len && d.class() == class, || "len or class".into())?;
    ensure(dev(d.download_bytes(), "download_bytes")? == host, || "device bytes != host bytes".into())?;
    ensure(dev(d.download(), "download")? == v, || "download != unpack".into())
}

/// The spec's live blocks, then `alloc(req)`: `Ok` or `OverCap` as modelled.
fn l15_cap(s: &ek::CapSpec) -> Result<(), String> {
    with_k2(true, || {
        let base = clean()?;
        k2::TEST_CAP.store(usize::MAX / 2, Relaxed);
        let r = (|| -> Result<(), String> {
            let (mut blocks, mut vecs) = (Vec::new(), Vec::new());
            for (i, &(bytes, h)) in s.held.iter().enumerate() {
                let v = m::sample_u64(bytes / 8, 0xca9 + i as u64);
                match h {
                    ek::Held::InUse => blocks.push(dev(k2::alloc(bytes, Class::Work), "in use")?),
                    ek::Held::Mirror => mirror::publish(&v, dev(DevBuf::upload(&v, Class::Work), "mirror")?),
                }
                vecs.push(v);
            }
            let used = k2::in_use_bytes() - base;
            ensure(used == s.in_use(), || format!("held {used} != spec {}", s.in_use()))?;
            k2::TEST_CAP.store(base + s.cap, Relaxed);
            let r = k2::alloc(s.req, cls(s.class));
            match (s.expect(), &r) {
                (ek::Expect::Ok, Ok(_)) => {}
                (ek::Expect::OverCap, Err(DevErr::OverCap { .. })) => {}
                (w, g) => return Err(format!("model {w:?}, device {:?}", g.as_ref().map(|b| b.bytes()))),
            }
            drop((r, blocks, vecs));
            Ok(())
        })();
        k2::TEST_CAP.store(0, Relaxed);
        r
    })
}

/// A last drop on a rayon worker is deferred to the owner's next K2 call.
fn l15_drop(s: &ek::DropSpec) -> Result<(), String> {
    use rayon::prelude::*;
    let v = m::sample_b(s.len, 0xd0d);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(s.threads).build().map_err(|e| e.to_string())?;
    for on in [false, true] {
        with_k2(on, || {
            let base = clean()?;
            let b = dev(DevBuf::upload(&v, Class::Work), "upload")?;
            let up = k2::in_use_bytes() - base;
            if s.view {
                let view = b.view();
                let clones: Vec<_> = (0..s.threads).map(|_| view.clone()).collect();
                drop(view);
                pool.install(|| clones.into_par_iter().for_each(drop));
            } else {
                pool.install(move || drop(b));
            }
            ensure(k2::deferred_len() == 1, || format!("k2={on}: deferred_len={}", k2::deferred_len()))?;
            ensure(k2::in_use_bytes() == base + up, || format!("k2={on}: freed on a worker"))?;
            let _ = dev(k2::alloc(0, Class::Work), "drain")?;
            k2::trim_pool();
            ensure(k2::deferred_len() == 0 && k2::in_use_bytes() == base, || format!("k2={on}: owner did not free"))
        })?;
    }
    Ok(())
}

/// A published vector changed in place: only gate mode refuses an equal fp.
fn l15_reuse_t<T: DevElem>(mut v: Vec<T>, s: &ek::ReuseSpec, flip: fn(T) -> T) -> Result<(), String> {
    with_k2(true, || {
        mirror::publish(&v, dev(DevBuf::upload(&v, Class::Work), "upload")?);
        ensure(mirror::lookup(&v).is_some(), || "equal bytes: no hit".into())?;
        let Some(i) = s.flip_at else { return Ok(()) };
        let fp0 = mirror::fingerprint(&v);
        v[i] = flip(v[i]);
        ensure((mirror::fingerprint(&v) == fp0) == s.fp_equal, || "fingerprint class != spec".into())?;
        let st0 = mirror::stale_count();
        // The key hashes every byte: a changed vector misses in both modes.
        ensure(mirror::lookup(&v).is_none(), || "a changed vector hit".into())?;
        ensure(mirror::stale_count() == st0, || "a miss counted stale".into())
    })
}

fn l15_reuse(s: &ek::ReuseSpec) -> Result<(), String> {
    let raw = ek::ElemTy::B.host_bytes(s.len, Fill::Rand, s.seed);
    match s.elem {
        ek::ElemTy::B => l15_reuse_t(B::unpack(&raw), s, |x| {
            let r = m::limb(x);
            B::from(if r == 0 { 1 } else { r - 1 })
        }),
        ek::ElemTy::U64 => l15_reuse_t(u64::unpack(&raw), s, |x| x.wrapping_add(1)),
        ek::ElemTy::I64 => l15_reuse_t(i64::unpack(&raw), s, |x| x.wrapping_add(1)),
        e => Err(format!("{e:?} is not a mirror key type of the spec")),
    }
}

/// Publish, touch, hold, then `need` bytes: the evicted set is the model's.
fn l15_lru(s: &ek::LruSpec) -> Result<(), String> {
    with_k2(true, || {
        let base = clean()?;
        k2::TEST_CAP.store(usize::MAX / 2, Relaxed);
        let r = (|| -> Result<(), String> {
            let vs: Vec<Vec<u64>> = s.sizes.iter().enumerate().map(|(i, &b)| m::sample_u64(b / 8, 0x1e0 + i as u64)).collect();
            for v in &vs {
                mirror::publish(v, dev(DevBuf::upload(v, Class::Work), "publish")?);
            }
            for &i in &s.touches {
                ensure(mirror::lookup(&vs[i]).is_some(), || format!("touch {i}"))?;
            }
            let held: Vec<_> = s.held.iter().map(|&i| mirror::lookup(&vs[i])).collect::<Option<Vec<_>>>().ok_or("held")?;
            ensure(k2::in_use_bytes() - base == s.sizes.iter().sum::<usize>(), || "published bytes".into())?;
            k2::TEST_CAP.store(base + s.cap, Relaxed);
            let r = k2::alloc(s.need, Class::Secret);
            let gone: Vec<usize> = (0..vs.len()).filter(|&i| !mirror::peek(&vs[i])).collect();
            match s.evicted() {
                Some(mut ev) => {
                    dev(r, "alloc")?;
                    ev.sort_unstable();
                    ensure(gone == ev, || format!("evicted {gone:?} != model {ev:?}"))?;
                }
                None => {
                    ensure(matches!(r, Err(DevErr::OverCap { .. })), || "model None: not OverCap".into())?;
                    ensure(gone.is_empty(), || format!("held views evicted {gone:?}"))?;
                }
            }
            drop(held);
            Ok(())
        })();
        k2::TEST_CAP.store(0, Relaxed);
        r
    })
}

/// Nested scopes: ending scope k forgets exactly the views of levels >= k.
fn l15_scope(s: &ek::ScopeSpec) -> Result<(), String> {
    with_k2(true, || {
        let (mut vs, mut scopes) = (Vec::new(), Vec::new());
        for (k, &n) in s.levels.iter().enumerate() {
            scopes.push(mirror::scope("l15-scope"));
            for j in 0..n {
                let v = m::sample_b(s.len, 0x5c0 + (k * 64 + j) as u64);
                mirror::publish(&v, dev(DevBuf::upload(&v, Class::Work), "publish")?);
                vs.push(v);
            }
        }
        let alive = |vs: &Vec<Vec<B>>| vs.iter().filter(|v| mirror::peek(v)).count();
        ensure(alive(&vs) == vs.len(), || "published views".into())?;
        for k in (0..s.levels.len()).rev() {
            drop(scopes.pop());
            let (a, w) = (alive(&vs), s.alive_after_end_of(k));
            ensure(a == w, || format!("after scope {k}: {a} alive, model {w}"))?;
        }
        Ok(())
    })
}

/// Repeated uploads: gate-mode `zero`, `reused` == the spec's model.
fn l15_secret(s: &ek::SecretUse, seed: u64) -> Result<(), String> {
    let host = s.host(seed);
    let v = B::unpack(&host);
    let o = match s.origin {
        ek::OriginTy::Fresh => Origin::Fresh,
        ek::OriginTy::Seeded => Origin::Seeded,
        ek::OriginTy::Stored => Origin::Stored,
        ek::OriginTy::Derived => Origin::Derived,
    };
    ensure(k2::seen_uses(&host, o) == 0, || "input bytes seen before".into())?;
    let d = priv_delta(|| {
        for _ in 0..s.uploads {
            dev(SecretBuf::upload_fresh(&v, o), "upload").map(drop)?;
        }
        Ok(())
    })?;
    let g = gate() as u64;
    let want = (g * if s.expect_zero() { s.uploads as u64 } else { 0 }, g * s.expect_reused() as u64, 0);
    ensure(d == want, || format!("counters {d:?} != model {want:?}"))
}

fn l15_misuse(x: ek::SecretMisuse) -> Result<(), String> {
    let v = m::sample_b(100, 0x315);
    match x {
        ek::SecretMisuse::PublishSecretView => with_k2(true, || {
            let n0 = mirror::entries();
            let d = priv_delta(|| {
                mirror::publish(&v, dev(DevBuf::upload(&v, Class::Secret), "upload")?);
                Ok(())
            })?;
            ensure(d == (0, 0, 1) && mirror::entries() == n0 && mirror::lookup(&v).is_none(), || format!("{d:?}"))
        }),
        ek::SecretMisuse::ViewOutlivesBuf => {
            let s = dev(SecretBuf::upload_fresh(&v, Origin::Seeded), "upload")?;
            let view = s.view();
            let d = priv_delta(|| {
                drop(s);
                Ok(())
            })?;
            drop(view);
            k2::drain_quarantine();
            ensure(d == (0, 0, 1), || format!("view outlived: {d:?}"))
        }
        // No `DevBuf` leaves a `SecretBuf`: publish is unreachable by type.
        ek::SecretMisuse::AdoptThenPublish => {
            let a = SecretBuf::adopt(dev(DevBuf::upload(&v, Class::Work), "work")?);
            let view = a.view();
            ensure(a.as_dev().class() == Class::Secret && view.class() == Class::Secret, || "adopted class".into())?;
            ensure(a.origin() == Origin::Derived && !view.owns_storage(), || "adopted origin or view".into())
        }
        ek::SecretMisuse::ClassOfViews => {
            for c in [Class::Work, Class::Persist, Class::Secret] {
                let view = dev(DevBuf::upload(&v, c), "upload")?.view();
                ensure(view.class() == c, || format!("{c:?} view class"))?;
            }
            let s = dev(SecretBuf::upload_fresh(&v, Origin::Seeded), "secret")?;
            ensure(s.view().class() == Class::Secret, || "SecretBuf view class".into())
        }
    }
}

fn name_seed(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn l15_one(c: &ek::Case) -> Result<(), String> {
    use ek::Kind as K;
    match &c.kind {
        K::RoundTrip(s) => {
            let host = s.host();
            for on in [false, true] {
                with_k2(on, || by_elem!(s.elem, l15_rt, &host, s.len, cls(s.class))).map_err(|e| format!("k2={on}: {e}"))?;
            }
            Ok(())
        }
        K::Cap(s) => l15_cap(s),
        K::Drop(s) => l15_drop(s),
        K::Fault(_) => Ok(()),
        K::Reuse(s) => l15_reuse(s),
        K::Lru(s) => l15_lru(s),
        K::Scope(s) => l15_scope(s),
        K::Secret(s) => l15_secret(s, name_seed(&c.name)),
        K::Misuse(x) => l15_misuse(*x),
    }
}

/// The `edges::k2` and big round trips; fault specs run in `l15_faults`.
fn l15_edges() -> Result<(), String> {
    let mut all = ek::cases();
    let small = all.len();
    ensure(small > 400, || format!("edges::k2 has {small} cases"))?;
    all.extend(ek::big_cases());
    let mut fails = Vec::new();
    let mut ran = 0usize;
    for c in all.iter().filter(|c| !matches!(c.kind, ek::Kind::Fault(_))) {
        ran += 1;
        if let Err(e) = l15_one(c) {
            fails.push(format!("{}: {e}", c.name));
        }
        let _ = pin_call_passes().map_err(|e| fails.push(format!("{}: after: {e}", c.name)));
    }
    println!("[K2-GK] l15 edges: {ran} of {} cases here ({} big), {} failed", all.len(), all.len() - small, fails.len());
    ensure(fails.is_empty(), || fails.iter().take(12).cloned().collect::<Vec<_>>().join("; "))
}

use crate::gpu1to1::edges::Fill;

/// One forced FFI step, K2 off and on: right error, no leak, clean CUDA.
#[cfg(feature = "gk_test")]
fn l15_fault(s: &ek::FaultSpec) -> Result<(), String> {
    use ek::Step as St;
    let class = cls(s.class);
    let v = m::sample_b(s.len, 0xfa17 ^ s.len as u64);
    for on in [false, true] {
        with_k2(on, || {
            let base = clean()?;
            let (_, _, m0) = k2::priv_counts();
            let mut held = Some(dev(DevBuf::upload(&v, class), "pre-upload")?);
            let mut want_m = 0u64;
            let ok = match s.step {
                St::Malloc => {
                    force(1);
                    let r = DevBuf::<B>::alloc(s.len, class).map(|_| ());
                    matches!(r, Err(DevErr::Alloc { .. }))
                }
                St::Memset => {
                    force(4);
                    let r = DevBuf::<B>::zeroed(s.len, class).map(|_| ());
                    want_m = (class == Class::Secret) as u64;
                    matches!(r, Err(DevErr::Cuda { .. }))
                }
                St::H2d => {
                    force(2);
                    matches!(DevBuf::upload(&v, class).map(|_| ()), Err(DevErr::Cuda { .. }))
                }
                St::D2h => {
                    force(3);
                    matches!(held.as_ref().map(|h| h.download().map(|_| ())), Some(Err(DevErr::Cuda { .. })))
                }
                St::Free => {
                    force(8);
                    drop(held.take());
                    true
                }
                St::StreamSync => {
                    force(9);
                    matches!(Stream::main().sync(), Err(DevErr::Cuda { .. }))
                }
                St::CopyStreamWait => {
                    force(6);
                    matches!(Stream::copy().wait_for(Stream::main()), Err(DevErr::Cuda { .. }))
                }
                St::HostAlloc => {
                    force(7);
                    let mut p: *mut c_void = std::ptr::null_mut();
                    // SAFETY: `p` is a valid out pointer; a forced error allocates nothing.
                    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_alloc(&mut p, 64) };
                    rc != 0 && p.is_null()
                }
                St::EventRecord => {
                    force(6);
                    matches!(Stream::main().wait_for(Stream::copy()), Err(DevErr::Cuda { .. }))
                }
            };
            force(0);
            ensure(ok, || format!("k2={on}: no error of the right kind"))?;
            if let Some(h) = held.take() {
                ensure(dev(h.download(), "post")? == v, || format!("k2={on}: held bytes changed"))?;
            }
            let _ = dev(k2::alloc(0, Class::Work), "drain")?;
            k2::trim_pool();
            k2::drain_quarantine();
            ensure(k2::in_use_bytes() == base, || format!("k2={on}: leak, in_use {} != {base}", k2::in_use_bytes()))?;
            ensure(k2::priv_counts().2 - m0 == want_m, || format!("k2={on}: mismatched moved by {}", k2::priv_counts().2 - m0))?;
            pin_call_passes().map_err(|e| format!("k2={on}: {e}"))
        })?;
    }
    Ok(())
}

#[cfg(feature = "gk_test")]
fn l15_faults() -> Result<(), String> {
    let all = ek::cases();
    let mut fails = Vec::new();
    let mut ran = 0usize;
    for c in &all {
        if let ek::Kind::Fault(s) = &c.kind {
            ran += 1;
            if let Err(e) = l15_fault(s) {
                fails.push(format!("{}: {e}", c.name));
            }
        }
    }
    println!("[K2-GK] l15 faults: {ran} cases, {} failed", fails.len());
    ensure(ran > 0 && fails.is_empty(), || fails.iter().take(12).cloned().collect::<Vec<_>>().join("; "))
}

#[cfg(not(feature = "gk_test"))]
fn l15_faults() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

// --- The transfer twins ---

const MAT: &str = "sub.1to1.k2.materialize";
const MAT_EXT: &str = "sub.1to1.k2.materialize_ext";
const ADOPT: &str = "sub.1to1.k2.adopt";
/// Transfer lengths, with both sides of the 2^21 u64 slot.
const XFER_LENS: &[usize] = &[1, 7, 4095, 4096, (1 << 20) + 3, 1 << 21, (1 << 21) + 1, (1 << 22) - 1, 1 << 22, (1 << 22) + 1];
const XFER_BIG: &[usize] = &[(1 << 24) + 5];

fn counts(site: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> String {
    let i = a.iter().zip(b).position(|(x, y)| x != y);
    format!("len {} vs {}, first difference at {i:?}", a.len(), b.len())
}

fn slots_wiped(what: &str) -> Result<(), String> {
    ensure(k2::xfer::slots_zero() != Some(false), || format!("{what}: a pinned slot was not wiped"))
}

/// The device arm is reached once per call: census device + 1, no failure.
fn one_device_visit(site: &str, c0: crate::gpu_dispatch::Counts, what: &str) -> Result<(), String> {
    let c1 = counts(site);
    ensure(c1.device == c0.device + 1 && c1.launch_failed == c0.launch_failed, || format!("{what}: census {c0:?} -> {c1:?}"))
}

/// Base limbs (any u64): materialize == `download_u64` + `conv_from_u64`, and
/// adopt of those values == `GpuMatrix::register(&conv_to_u64(..))`.
fn xfer_one_b(raw: &[u64], what: &str) -> Result<(), String> {
    let n = raw.len();
    let g = crate::gpu_ntt::GpuMatrix::register(raw).ok_or("pin register")?;
    let pin = crate::backend::conv_from_u64(g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?);
    let c0 = counts(MAT);
    let tw = k2::hook_materialize(&g, n).ok_or_else(|| format!("{what}: materialize twin gave None"))?;
    one_device_visit(MAT, c0, what)?;
    ensure(tw == pin, || format!("{what}: materialize {}", first_diff(&tw, &pin)))?;
    slots_wiped(what)?;
    let want = crate::backend::conv_to_u64(&pin);
    let c0 = counts(ADOPT);
    let m = k2::hook_adopt(&pin).ok_or_else(|| format!("{what}: adopt twin gave None"))?;
    one_device_visit(ADOPT, c0, what)?;
    ensure(m.len_u64() == n, || format!("{what}: adopt length {}", m.len_u64()))?;
    let back = m.download_u64().map_err(|rc| format!("{what}: adopt download rc={rc}"))?;
    ensure(back == want, || format!("{what}: adopt {}", first_diff(&back, &want)))?;
    let pin_m = crate::gpu_ntt::GpuMatrix::register(&want).ok_or("pin register 2")?;
    ensure(pin_m.download_u64().ok() == Some(back), || format!("{what}: adopt != pin register"))?;
    slots_wiped(what)
}

/// Ext: `n` (c0, c1) pairs as `2 n` limbs; twin == `conv_ext_from_u64`.
fn xfer_one_e(raw2: &[u64], what: &str) -> Result<(), String> {
    let n = raw2.len() / 2;
    let g = crate::gpu_ntt::GpuMatrix::register(raw2).ok_or("pin register ext")?;
    let pin = crate::backend::conv_ext_from_u64(&g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?);
    let c0 = counts(MAT_EXT);
    let tw = k2::hook_materialize_ext(&g, n).ok_or_else(|| format!("{what}: materialize_ext twin gave None"))?;
    one_device_visit(MAT_EXT, c0, what)?;
    ensure(tw == pin, || format!("{what}: materialize_ext {}", first_diff(&tw, &pin)))?;
    slots_wiped(what)
}

fn le_u64(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()
}

fn xfer_set(lens: &[usize], all_fills: bool) -> Result<usize, String> {
    let fills: &[Fill] = &[Fill::Rand, Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::OneAtFirst, Fill::OneAtLast];
    let ext_fills: &[Fill] = &[Fill::C1Zero, Fill::C0Zero];
    let mut ran = 0;
    for &n in lens {
        let fs = if all_fills { fills } else { &fills[..1] };
        for &f in fs {
            let what = format!("n={n} fill={}", f.tag());
            xfer_one_b(&le_u64(&ek::ElemTy::B.host_bytes(n, f, 0x5eed ^ n as u64)), &format!("B {what}"))?;
            xfer_one_e(&le_u64(&ek::ElemTy::E.host_bytes(n, f, 0x5eed ^ n as u64)), &format!("E {what}"))?;
            ran += 2;
        }
        if all_fills {
            for &f in ext_fills {
                xfer_one_e(&le_u64(&ek::ElemTy::E.host_bytes(n, f, 0xe5 ^ n as u64)), &format!("E n={n} fill={}", f.tag()))?;
                ran += 1;
            }
        }
    }
    Ok(ran)
}

/// The B and E round-trip cases (both sets), then the transfer lengths.
fn xfer_edges() -> Result<(), String> {
    let mut all = ek::cases();
    all.extend(ek::big_cases());
    let mut ran = 0;
    for c in &all {
        if let ek::Kind::RoundTrip(s) = &c.kind {
            if s.len == 0 || !matches!(s.class, ek::ClassTy::Work) {
                continue;
            }
            match s.elem {
                ek::ElemTy::B => xfer_one_b(&le_u64(&s.host()), &c.name)?,
                ek::ElemTy::E => xfer_one_e(&le_u64(&s.host()), &c.name)?,
                _ => continue,
            }
            ran += 1;
        }
    }
    ensure(ran >= 20, || format!("only {ran} L15 round-trip cases ran"))?;
    let own = xfer_set(XFER_LENS, true)? + xfer_set(XFER_BIG, false)?;
    println!("[K2-GK] xfer edges: {ran} L15 cases, {own} own cases");
    pin_call_passes()
}

/// Limbs at or above p: the twins convert per element as the pin does.
fn xfer_off_canonical() -> Result<(), String> {
    for n in [1usize, 5, (1 << 21) + 3] {
        let raw: Vec<u64> = (0..n as u64).map(|i| [m::P, m::P + 1, u64::MAX, m::P + (i % 997), i][(i % 5) as usize]).collect();
        xfer_one_b(&raw, &format!("off-canonical n={n}"))?;
        let raw2: Vec<u64> = raw.iter().flat_map(|&x| [x, x ^ 1]).collect();
        xfer_one_e(&raw2, &format!("off-canonical ext n={n}"))?;
    }
    Ok(())
}

/// The pin oracle with `ZKML_GPU_XFER_PINNED=all` floors (1, 1), then back.
fn xfer_floors_all() -> Result<(), String> {
    // SAFETY: a setter of 2 statics in cuda/host_xfer.cu.
    unsafe { zkml_xfer_set_floors(1, 1) };
    let r = xfer_set(&[7, 4095, (1 << 21) + 1], true);
    // SAFETY: as above; the pin defaults (cuda/host_xfer.cu:21, :24).
    unsafe { zkml_xfer_set_floors(128 << 20, 32 << 20) };
    r.map(|_| ())
}

/// A length that is not the handle's, or an empty buffer: `None` before the
/// probe (no census visit), so the pin lines decide as before.
fn xfer_census() -> Result<(), String> {
    let raw = le_u64(&ek::ElemTy::B.host_bytes(4096, Fill::Rand, 3));
    let g = crate::gpu_ntt::GpuMatrix::register(&raw).ok_or("pin register")?;
    let v0 = [counts(MAT).visits(), counts(MAT_EXT).visits(), counts(ADOPT).visits()];
    ensure(k2::hook_materialize(&g, 4095).is_none() && k2::hook_materialize(&g, 0).is_none(), || "materialize: bad n".into())?;
    ensure(k2::hook_materialize_ext(&g, 4096).is_none() && k2::hook_materialize_ext(&g, 2049).is_none(), || "ext: bad n".into())?;
    ensure(k2::hook_adopt(&[]).is_none(), || "adopt: empty".into())?;
    let v1 = [counts(MAT).visits(), counts(MAT_EXT).visits(), counts(ADOPT).visits()];
    ensure(v0 == v1, || format!("a refused shape visited a probe: {v0:?} -> {v1:?}"))?;
    xfer_one_b(&raw, "census B")?;
    xfer_one_e(&raw, "census E")?;
    for k in k2::KEYS {
        ensure(counts(k).device > 0, || format!("{k}: no device record"))?;
    }
    Ok(())
}

/// A forced copy, alloc or event error at each chunk: `None`, census
/// `launch_failed` + 1, clean CUDA, wiped slots; then the twin works again.
#[cfg(feature = "gk_test")]
fn xfer_forced() -> Result<(), String> {
    fn skip(step: i32, skip: i32) {
        // SAFETY: a test setter of 2 statics in k2_arena.cu.
        unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail_skip(step, skip) };
    }
    let n = (1 << 22) + 1;
    let raw = le_u64(&ek::ElemTy::B.host_bytes(n, Fill::Rand, 11));
    let g = crate::gpu_ntt::GpuMatrix::register(&raw).ok_or("pin register")?;
    let pin = crate::backend::conv_from_u64(g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?);
    let host_b = pin.clone();
    let chunks = m::xfer_chunks(n, k2::xfer::SLOT_BYTES / 8).len() as i32;
    ensure(chunks == 3, || format!("{chunks} chunks"))?;
    let mut runs: Vec<(String, i32, i32, &str)> = Vec::new();
    for k in 0..chunks {
        runs.push((format!("d2h chunk {k}"), 3, k, MAT));
        runs.push((format!("h2d chunk {k}"), 2, k, ADOPT));
        runs.push((format!("ext d2h chunk {k}"), 3, k, MAT_EXT));
    }
    runs.push(("adopt malloc".into(), 1, 0, ADOPT));
    if !Stream::copy().is_main() {
        runs.push(("materialize stream wait".into(), 6, 0, MAT));
    }
    runs.push(("slot host alloc".into(), 7, 0, MAT));
    let n_ext = (1 << 21) + 1;
    let ext_raw = le_u64(&ek::ElemTy::E.host_bytes(n_ext, Fill::Rand, 12));
    ensure(m::xfer_chunks(2 * n_ext, k2::xfer::SLOT_BYTES / 8).len() == 3, || "ext chunks".into())?;
    let ge = crate::gpu_ntt::GpuMatrix::register(&ext_raw).ok_or("pin register ext")?;
    for (what, step, k, site) in runs {
        if step == 7 {
            k2::xfer::free_slots_for_tests();
        }
        let c0 = counts(site);
        skip(step, k);
        let none = match site {
            MAT => k2::hook_materialize(&g, n).is_none(),
            MAT_EXT => k2::hook_materialize_ext(&ge, n_ext).is_none(),
            _ => k2::hook_adopt(&host_b).is_none(),
        };
        force(0);
        ensure(none, || format!("{what}: the twin did not fall back"))?;
        let c1 = counts(site);
        ensure(c1.launch_failed == c0.launch_failed + 1 && c1.device == c0.device, || format!("{what}: census {c0:?} -> {c1:?}"))?;
        pin_call_passes().map_err(|e| format!("{what}: {e}"))?;
        slots_wiped(&what)?;
    }
    let tw = k2::hook_materialize(&g, n).ok_or("after the faults: materialize None")?;
    ensure(tw == pin, || "after the faults: materialize differs".into())?;
    pin_call_passes()
}

#[cfg(not(feature = "gk_test"))]
fn xfer_forced() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// Bench (timing only with `L5_BENCH=1`, on a quiet box): the host and
/// copy parts of `res.materialize`, `res.adopt`, `res.materialize_ext`. Each
/// timed run also checks its round trip, so a run never passes on wrong bytes.
fn bench_step16() -> Result<(), String> {
    if std::env::var("L5_BENCH").ok().as_deref() != Some("1") {
        println!("[K2-BENCH] not run (L5_BENCH unset)");
        return Ok(());
    }
    let pinned = std::env::var("ZKML_GPU_XFER_PINNED").unwrap_or_default();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    for n in [(1usize << 20) + 3, (1 << 22) - 1, 1 << 22, 1 << 24, 1 << 26] {
        let host = m::sample_b(n, 0xb16 + n as u64);
        let mut t = vec![Vec::new(); 9];
        for _ in 0..3 {
            dev(Stream::main().sync(), "sync")?;
            let t0 = std::time::Instant::now();
            let v = crate::backend::par_to_vec(&host);
            t[0].push(ms(t0));
            let t0 = std::time::Instant::now();
            let u = crate::backend::conv_to_u64(&v);
            t[1].push(ms(t0));
            let t0 = std::time::Instant::now();
            let g = crate::gpu_ntt::GpuMatrix::register(&u).ok_or("register")?;
            t[2].push(ms(t0));
            dev(Stream::main().sync(), "sync")?;
            let t0 = std::time::Instant::now();
            let d = crate::backend::d2h_dest::<u64>(n);
            t[3].push(ms(t0));
            drop(d);
            let t0 = std::time::Instant::now();
            let back = g.download_u64().map_err(|rc| format!("download rc={rc}"))?;
            t[4].push(ms(t0));
            let t0 = std::time::Instant::now();
            let b = crate::backend::conv_from_u64(back);
            t[5].push(ms(t0));
            let t0 = std::time::Instant::now();
            let c = b.clone();
            t[6].push(ms(t0));
            ensure(c == host, || format!("n={n}: round trip"))?;
            let ue: Vec<u64> = u.iter().flat_map(|&x| [x, x]).collect();
            let ge = crate::gpu_ntt::GpuMatrix::register(&ue).ok_or("register ext")?;
            dev(Stream::main().sync(), "sync")?;
            let t0 = std::time::Instant::now();
            let be = ge.download_u64().map_err(|rc| format!("download ext rc={rc}"))?;
            t[7].push(ms(t0));
            let t0 = std::time::Instant::now();
            let e = crate::backend::conv_ext_from_u64(&be);
            t[8].push(ms(t0));
            ensure(e.len() == n && e[n - 1] == E::new(host[n - 1], host[n - 1]), || format!("n={n}: ext"))?;
        }
        let r: Vec<String> = t.into_iter().map(|v| format!("{:.3}", med(v))).collect();
        println!(
            "[K2-BENCH] n={n} pinned={pinned} par_to_vec_ms={} conv_to_u64_ms={} register_ms={} d2h_dest_ms={} download_u64_ms={} conv_from_u64_ms={} clone_ms={} ext_download_2n_ms={} conv_ext_ms={}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]
        );
    }
    Ok(())
}

// ---- R-12 / R-13 (spec section 5) ---------------------------------------

use crate::gpu1to1::k2::slab;
#[cfg(feature = "gk_test")]
use std::sync::atomic::Ordering as AO;

/// A fresh slab of `bytes` for one case; freed after it.
fn with_slab_of(bytes: usize, f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    slab::teardown_for_tests();
    dev(slab::setup(bytes), "slab setup")?;
    let mut out = Err("not run".to_string());
    flags::with_slab(true, || out = f());
    let (cap, top, _) = slab::usage().ok_or("no slab")?;
    slab::teardown_for_tests();
    out?;
    ensure(top == 0, || format!("slab top {top} of {cap} at the end of the case"))
}

#[cfg(feature = "gk_test")]
fn poison_words(v: &[E]) -> usize {
    let w = slab::POISON_WORD;
    v.iter().filter(|x| m::limb(x.c0) == w || m::limb(x.c1) == w).count()
}

/// R-12 (c), (d): the stream forms equal the model bytes on a non-blocking
/// stream, and the ring slots are wiped after each transfer.
fn stream_forms() -> Result<(), String> {
    let c = Stream::compute();
    ensure(!c.is_main(), || "compute stream is stream 0".into())?;
    ensure(Stream::compute() == c, || "compute stream not reused".into())?;
    for &n in DEV_LENS {
        let b = m::sample_b(n, 0xB0 ^ n as u64);
        let e = m::sample_e(n, 0xE0 ^ n as u64);
        let u = m::sample_u32(n, 0x30 ^ n as u64);
        let bd = dev(DevBuf::upload_on(&b, Class::Work, c), "upload_on B")?;
        ensure(dev(bd.download_on(c), "download_on B")? == b, || format!("B n={n}"))?;
        ensure(dev(bd.download(), "legacy download B")? == b, || format!("B legacy n={n}"))?;
        let ed = dev(DevBuf::upload_on(&e, Class::Work, c), "upload_on E")?;
        ensure(dev(ed.download_on(c), "download_on E")? == e, || format!("E n={n}"))?;
        let ud = dev(DevBuf::upload_on(&u, Class::Work, c), "upload_on u32")?;
        ensure(dev(ud.download_on(c), "download_on u32")? == u, || format!("u32 n={n}"))?;
        let mut bytes = vec![0u8; n * 8];
        B::pack(&b, &mut bytes);
        let raw = dev(DevBuf::<B>::alloc(n, Class::Work), "alloc")?;
        dev(k2::h2d_bytes_on(raw.ptr() as *mut c_void, &bytes, c), "h2d_bytes_on")?;
        let mut back = vec![0xEEu8; bytes.len()];
        dev(k2::d2h_bytes_on(&mut back, raw.ptr() as *const c_void, c), "d2h_bytes_on")?;
        ensure(back == bytes, || format!("bytes n={n}"))?;
        let z = dev(DevBuf::<B>::zeroed_on(n, Class::Work, c), "zeroed_on")?;
        ensure(dev(z.download_on(c), "zeroed")?.iter().all(|x| m::limb(*x) == 0), || format!("zeroed n={n}"))?;
        ensure(k2::xfer::slots_zero() != Some(false), || format!("slots not wiped n={n}"))?;
    }
    Ok(())
}

/// R-12 (a): LIFO regions. Allocation offsets follow the stack, a release
/// below a live buffer is refused, a stale mark is refused, the released
/// range is scrubbed, and the space is reused at the same offsets.
fn slab_lifo() -> Result<(), String> {
    with_slab_of(64 << 20, || {
        let c = Stream::compute();
        let v = m::sample_e(10_000, 0x51);
        let m0 = dev(slab::mark(), "mark")?;
        let a = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "a")?;
        let m1 = dev(slab::mark(), "mark 1")?;
        let b = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "b")?;
        ensure(a.in_slab() && b.in_slab(), || "not in the slab".into())?;
        let (pa, pb) = (a.as_dev_on(c).map_err(|e| format!("{e:?}"))?.ptr() as usize, b.as_dev_on(c).map_err(|e| format!("{e:?}"))?.ptr() as usize);
        ensure(pb == pa + m1.offset() - m0.offset(), || "b is not on top of a".into())?;
        ensure(slab::release_to(m1, c).is_err(), || "release_to below live b passed".into())?;
        ensure(dev(b.download_on(c), "b back")? == v, || "b bytes".into())?;
        b.release(c);
        dev(slab::release_to(m1, c), "release b")?;
        ensure(slab::usage().map(|u| u.1) == Some(m1.offset()), || "top not at m1".into())?;
        // The scrub of b's range has landed after a sync of `c`.
        dev(c.sync(), "sync")?;
        let mut raw = vec![0xEEu8; v.len() * 16];
        dev(k2::d2h_bytes_on(&mut raw, pb as *const c_void, c), "read released")?;
        let want = if gate() { 0xA5 } else { 0 };
        ensure(raw.iter().all(|&x| x == want), || "released range not scrubbed".into())?;
        let b2 = dev(SecretBuf::<E>::alloc_on(v.len(), c), "b2")?;
        let p2 = b2.as_dev_on(c).map_err(|e| format!("{e:?}"))?.ptr() as usize;
        ensure(p2 == pb, || "LIFO reuse at another offset".into())?;
        drop(b2);
        drop(a);
        dev(slab::release_to(m0, c), "release all")?;
        ensure(slab::release_to(m1, c).is_err(), || "stale mark passed".into())?;
        let r = SecretBuf::<u64>::alloc_on(65 << 20, c);
        ensure(matches!(r, Err(DevErr::OverCap { .. })), || "past the cap did not give OverCap".into())
    })
}

#[cfg(feature = "gk_test")]
/// One R-13 run: upload on `a`, a slow reader on `b` copies the pad to `out`,
/// release on `a`. Returns the downloaded copy and its device leaf hashes.
fn r13_run(v: &[E], a: Stream, b: Stream) -> Result<(Vec<E>, Vec<crate::gpu1to1::core::Digest>), String> {
    let region = dev(slab::Region::open(a), "region")?;
    let out = dev(DevBuf::<E>::alloc(v.len(), Class::Work), "out")?;
    {
        let sp = dev(SecretBuf::upload_on(v, Origin::Fresh, a), "upload_on")?;
        let src = sp.as_dev_on(b).map_err(|e| format!("{e:?}"))?.ptr();
        // SAFETY: both buffers hold `2 v.len()` u64; a test kernel on `b`.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_test_slow_copy(out.ptr() as *mut c_void, src as *const c_void, 2 * v.len(), 200_000_000, b.raw())
        };
        ensure(rc == 0, || format!("slow copy rc={rc}"))?;
        sp.release(a);
    }
    dev(region.close(), "release_to")?;
    dev(b.sync(), "sync b")?;
    dev(a.sync(), "sync a")?;
    let back = dev(out.download_on(b), "download out")?;
    let leaves = dev(crate::gpu1to1::k5::leaves_ext(&out, crate::gpu1to1::k5::Hash::Keccak256), "leaves")?;
    let hashed = dev(leaves.download(), "leaves download")?;
    Ok((back, hashed))
}

/// R-13 gate: 2 non-blocking streams, async poison scrub. With the reader
/// waits the copy equals the pad and its leaf hashes equal the reference;
/// with the waits removed (mutant) the poison must show, or the case cannot
/// see a race and fails.
#[cfg(feature = "gk_test")]
fn r13_poison_gate() -> Result<(), String> {
    with_slab_of(64 << 20, || {
        let (a, b) = (Stream::fresh_for_tests(), Stream::fresh_for_tests());
        ensure(!a.is_main() && !b.is_main() && a != b, || "need 2 non-blocking streams".into())?;
        let v = m::sample_e(1 << 16, 0x13);
        let reference = dev(DevBuf::upload(&v, Class::Work), "ref")?;
        let want = dev(dev(crate::gpu1to1::k5::leaves_ext(&reference, crate::gpu1to1::k5::Hash::Keccak256), "ref leaves")?.download(), "ref leaves back")?;
        slab::TEST_POISON.store(true, AO::Relaxed);
        let seen0 = slab::counts().5;
        let good = r13_run(&v, a, b);
        slab::TEST_SKIP_READER_WAIT.store(true, AO::Relaxed);
        let bad = r13_run(&v, a, b);
        slab::TEST_SKIP_READER_WAIT.store(false, AO::Relaxed);
        slab::TEST_POISON.store(false, AO::Relaxed);
        let (back, hashed) = good?;
        ensure(back == v, || format!("copy differs from the pad ({} poison words)", poison_words(&back)))?;
        ensure(poison_words(&back) == 0, || "poison in the downloaded copy".into())?;
        ensure(hashed == want, || "hashed copy differs from the reference hash".into())?;
        let (bback, bhash) = bad?;
        let seen = slab::counts().5 - seen0;
        println!("[K2-R13] waits_on poison_words=0 | mutant poison_words={} hash_differs={} poison_seen_counter={seen}", poison_words(&bback), bhash != want);
        ensure(poison_words(&bback) > 0 && bhash != want, || "mutant (no reader wait) showed no poison: the race is not exercised".into())
    })
}

#[cfg(not(feature = "gk_test"))]
fn r13_poison_gate() -> Result<(), String> {
    Err("needs --features gk_test (the slow reader kernel)".into())
}

/// One writer run: a slow writer on `b` fills a slab buffer homed on `a`,
/// the region is released on `a` (with the waits `skip` names removed).
/// After both streams finish: (scrub words, other words) in the range.
#[cfg(feature = "gk_test")]
fn r13_writer_run(v: &[E], a: Stream, b: Stream, skip: (bool, bool)) -> Result<(usize, usize), String> {
    let src = dev(DevBuf::upload_on(v, Class::Work, b), "src")?;
    let region = dev(slab::Region::open(a), "region")?;
    let mut sp = dev(SecretBuf::<E>::alloc_on(v.len(), a), "alloc_on")?;
    let dst = sp.as_dev_mut_on(b).map_err(|e| format!("{e:?}"))?.ptr() as usize;
    // SAFETY: both buffers hold `2 v.len()` u64; a test kernel on `b`.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_test_slow_copy(dst as *mut c_void, src.ptr() as *const c_void, 2 * v.len(), 200_000_000, b.raw())
    };
    ensure(rc == 0, || format!("slow copy rc={rc}"))?;
    sp.release(a);
    slab::TEST_SKIP_READER_WAIT.store(skip.0, AO::Relaxed);
    slab::TEST_SKIP_WRITER_WAIT.store(skip.1, AO::Relaxed);
    let r = region.close();
    slab::TEST_SKIP_READER_WAIT.store(false, AO::Relaxed);
    slab::TEST_SKIP_WRITER_WAIT.store(false, AO::Relaxed);
    dev(r, "release_to")?;
    dev(a.sync(), "sync a")?;
    dev(b.sync(), "sync b")?;
    let mut raw = vec![0u8; v.len() * 16];
    dev(k2::d2h_bytes_on(&mut raw, dst as *const c_void, a), "read the released range")?;
    let words = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")));
    let scrub = words.filter(|&w| w == slab::POISON_WORD).count();
    Ok((scrub, 2 * v.len() - scrub))
}

/// R-12 (a), R-13 writer gate: a slow writer on stream B, release on A.
/// With the writer wait the range holds only the scrub pattern after the
/// scrub; with the reader waits removed it still does; with the writer
/// wait removed (mutant) the written bytes must outlive the scrub.
#[cfg(feature = "gk_test")]
fn r13_writer_gate() -> Result<(), String> {
    with_slab_of(64 << 20, || {
        let (a, b) = (Stream::fresh_for_tests(), Stream::fresh_for_tests());
        ensure(!a.is_main() && !b.is_main() && a != b, || "need 2 non-blocking streams".into())?;
        let v = m::sample_e(1 << 16, 0x1B);
        slab::TEST_POISON.store(true, AO::Relaxed);
        let good = r13_writer_run(&v, a, b, (false, false));
        let no_r = r13_writer_run(&v, a, b, (true, false));
        let bad = r13_writer_run(&v, a, b, (false, true));
        slab::TEST_POISON.store(false, AO::Relaxed);
        let (good, no_r, bad) = (good?, no_r?, bad?);
        println!(
            "[K2-R13] writer waits_on scrub_words={} other_words={} | readers_skipped other_words={} | mutant (no writer wait) other_words={}",
            good.0, good.1, no_r.1, bad.1
        );
        ensure(good.1 == 0, || format!("{} written words outlived the scrub", good.1))?;
        ensure(no_r.1 == 0, || "the writer wait did not order the scrub on its own".into())?;
        ensure(bad.1 > 0, || "mutant (no writer wait) left only scrub bytes: the race is not exercised".into())
    })
}

#[cfg(not(feature = "gk_test"))]
fn r13_writer_gate() -> Result<(), String> {
    Err("needs --features gk_test (the slow writer kernel)".into())
}

/// R-12 (a): an allocation on stream `b` over bytes that a delayed scrub on
/// `a` will clear waits for that scrub. The mutant (no wait) must lose data.
#[cfg(feature = "gk_test")]
fn r13_reuse_wait() -> Result<(), String> {
    with_slab_of(64 << 20, || {
        let (a, b) = (Stream::fresh_for_tests(), Stream::fresh_for_tests());
        let v = m::sample_e(1 << 16, 0x14);
        let w = m::sample_e(1 << 16, 0x15);
        let run = |skip: bool| -> Result<Vec<E>, String> {
            let m0 = dev(slab::mark(), "mark")?;
            dev(SecretBuf::upload_on(&v, Origin::Fresh, a), "first")?.release(a);
            // SAFETY: a test kernel on `a`.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_test_spin(200_000_000, a.raw()) };
            ensure(rc == 0, || format!("spin rc={rc}"))?;
            dev(slab::release_to(m0, a), "release_to")?;
            slab::TEST_SKIP_REUSE_WAIT.store(skip, AO::Relaxed);
            let r = SecretBuf::upload_on(&w, Origin::Fresh, b);
            slab::TEST_SKIP_REUSE_WAIT.store(false, AO::Relaxed);
            let s2 = dev(r, "second")?;
            dev(a.sync(), "sync a")?;
            let back = dev(s2.download_on(b), "back");
            s2.release(b);
            dev(slab::release_to(m0, b), "release 2")?;
            back
        };
        slab::TEST_POISON.store(true, AO::Relaxed);
        let good = run(false);
        let bad = run(true);
        slab::TEST_POISON.store(false, AO::Relaxed);
        ensure(good? == w, || "reuse with the wait lost data".into())?;
        let bad = bad?;
        println!("[K2-R13] reuse mutant poison_words={}", poison_words(&bad));
        ensure(bad != w, || "mutant (no reuse wait) kept the data: the race is not exercised".into())
    })
}

#[cfg(not(feature = "gk_test"))]
fn r13_reuse_wait() -> Result<(), String> {
    Err("needs --features gk_test (the spin kernel)".into())
}

/// R-13: a port-form secret read on another stream and dropped counts
/// `mismatched` and syncs the device before the scrub (K0 scan c bans the
/// spec's debug panic). A stream form dropped without `release` uses its home
/// stream and counts nothing.
fn r13_drop_without_stream() -> Result<(), String> {
    let other = Stream::compute();
    let v = m::sample_b(4096, 0x16);
    let d = priv_delta(|| {
        let s = dev(SecretBuf::upload_fresh(&v, Origin::Seeded), "upload")?;
        s.as_dev_on(other).map_err(|e| format!("{e:?}"))?;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(s)));
        ensure(r.is_ok(), || "drop panicked".into())
    })?;
    ensure(d.2 == 1, || format!("mismatched moved by {}", d.2))?;
    let d = priv_delta(|| {
        let s = dev(SecretBuf::upload_on(&v, Origin::Seeded, other), "upload_on")?;
        s.as_dev_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
        drop(s);
        Ok(())
    })?;
    ensure(d == (0, 0, 0), || format!("home-stream drop moved {d:?}"))?;
    if gate() {
        k2::drain_quarantine();
    }
    Ok(())
}

/// The A7 twins (H13, H14) give the same values with the slab on and off.
fn a7_slab_equal() -> Result<(), String> {
    let (m_rows, pad_cols) = (16usize, 64usize);
    let pad = m::sample_b(m_rows * pad_cols, 0x17);
    let eq = m::sample_e(m_rows, 0x18);
    let mm = 64usize;
    let r = m::sample_e(mm + mm / 2, 0x19);
    let mut off = (None, None);
    flags::with_slab(false, || {
        off = (crate::gpu1to1::a7::hook_pad_combine(&pad, m_rows, pad_cols, &eq), crate::gpu1to1::a7::hook_mask_encode(&r, mm, 2 * mm));
    });
    let mut on = (None, None);
    let (a0, r0, f0, ..) = slab::counts();
    with_slab_of(64 << 20, || {
        on = (crate::gpu1to1::a7::hook_pad_combine(&pad, m_rows, pad_cols, &eq), crate::gpu1to1::a7::hook_mask_encode(&r, mm, 2 * mm));
        let (a, rel, f, ..) = slab::counts();
        println!("[K2-R12] a7 slab allocs={} releases={} refused={}", a - a0, rel - r0, f - f0);
        ensure(a - a0 == 4 && rel - r0 == 2, || format!("a7 slab path not taken: allocs={} releases={}", a - a0, rel - r0))?;
        ensure(f == f0, || "a region release was refused".into())
    })?;
    ensure(off.0.is_some() && off.1.is_some(), || "block forms fell back".into())?;
    ensure(on.0 == off.0, || "H13 differs with the slab".into())?;
    ensure(on.1 == off.1, || "H14 differs with the slab".into())
}

/// R-12 (a): with `cudaMalloc`, `cudaFree` and the stream sync forced to
/// fail, slab allocation, release and the release scrub still succeed.
#[cfg(feature = "gk_test")]
fn slab_no_driver_calls() -> Result<(), String> {
    with_slab_of(16 << 20, || {
        let c = Stream::compute();
        let mut out = Ok(());
        for (step, what) in [(1, "malloc"), (8, "free"), (9, "sync")] {
            let m0 = dev(slab::mark(), "mark")?;
            force(step);
            let r = (|| {
                for _ in 0..64 {
                    let s = SecretBuf::<u64>::alloc_on(4096, c)?;
                    s.release(c);
                }
                slab::release_to(m0, c)
            })();
            force(0);
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            if let Err(e) = r {
                out = Err(format!("forced {what}: {e:?}"));
            }
        }
        out
    })
}

#[cfg(not(feature = "gk_test"))]
fn slab_no_driver_calls() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

// ---- R-12 (a), (b0), (g), R-11 capture, slab verdict ---------------------

use crate::gpu1to1::k2::host_store::{self, HostSecret, Kind as HKind};
use crate::gpu1to1::model::slab as plan;

/// R-12 (a): the slab is made only by setup, at the plan size; a plan past
/// the free device memory is refused before any slab exists.
fn setup_planned_case() -> Result<(), String> {
    slab::teardown_for_tests();
    let mut no_lazy = Ok(());
    flags::with_slab(true, || {
        no_lazy = ensure(!slab::ensure() && !slab::is_setup(), || "ensure() made a slab".into());
    });
    no_lazy?;
    let r = slab::setup_planned(usize::MAX >> 4);
    ensure(r.is_err() && !slab::is_setup(), || format!("an over-size plan was not refused: {r:?}"))?;
    if flags::slab_bytes().is_some() {
        return Err("ZKML_1TO1_SLAB_BYTES is set: the plan size cannot be checked".into());
    }
    let want = 3 << 20;
    let got = slab::setup_planned(want);
    let u = slab::usage();
    let p = slab::plan_bytes();
    slab::teardown_for_tests();
    ensure(got == Ok(want), || format!("setup_planned: {got:?}"))?;
    ensure(u.map(|u| u.0) == Some(want) && p == Some(want), || format!("cap {u:?} plan {p:?}"))
}

fn parts_equal(a: &Option<crate::gpu1to1::k5::CommitParts>, b: &Option<crate::gpu1to1::k5::CommitParts>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.levels == y.levels && x.encoded_col == y.encoded_col,
        _ => false,
    }
}

const Q: usize = zkml_verifier::sound_inference::MIN_PCS_QUERIES;

fn k5_commit_at(nv: usize, hiding: bool, seed: u64) -> Option<crate::gpu1to1::k5::CommitParts> {
    let (rows, cols, pad) = plan::ligero_shape(nv, Q, hiding);
    let evals = m::sample_b(rows * cols, seed);
    let padv = m::sample_b(rows * pad, seed ^ 0x9e37);
    crate::gpu1to1::k5::hook_commit(&evals, &padv, pad, rows, cols, 2 * cols, false, true)
}

/// R-12 (g) commit region: K5 `commit_o` with the slab (pad, encoding,
/// transpose) gives the block form's levels and columns, open and padded.
fn k5_slab_equal() -> Result<(), String> {
    for (nv, hiding) in [(8usize, false), (9, true), (12, true), (13, false)] {
        let mut off = None;
        flags::with_slab(false, || off = k5_commit_at(nv, hiding, 0x50 + nv as u64));
        let mut on = None;
        let (a0, r0, ..) = slab::counts();
        with_slab_of(16 << 20, || {
            on = k5_commit_at(nv, hiding, 0x50 + nv as u64);
            let (a, r, ..) = slab::counts();
            let want = if hiding { 3 } else { 2 };
            ensure(a - a0 == want && r - r0 == 1, || format!("nv={nv}: slab allocs {} releases {}", a - a0, r - r0))
        })?;
        ensure(off.is_some(), || format!("nv={nv}: block commit fell back"))?;
        ensure(parts_equal(&on, &off), || format!("nv={nv} hiding={hiding}: slab commit differs"))?;
    }
    Ok(())
}

fn toy_shape() -> plan::ProofShape {
    plan::ProofShape {
        n_s_vars: 3,
        n_model_vars: 4,
        n_ff_vars: 5,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_vocab_vars: 5,
        queries: Q,
        hiding: true,
    }
}

/// R-12 (g), R-10: the slab is made at the port plan's high-water mark; K5
/// and A7 calls inside the bound keep the peak at or below it; a commit past
/// the bound counts `over_plan` and takes the block path (same bytes).
fn plan_high_water() -> Result<(), String> {
    let sh = toy_shape();
    let nv_max = plan::port_max_commit_vars(&sh);
    let hw = plan::port_plan(&sh).high_water()?;
    slab::teardown_for_tests();
    slab::setup_planned(hw).map_err(|e| format!("setup_planned: {e}"))?;
    let mut out = Ok(());
    flags::with_slab(true, || {
        out = (|| -> Result<(), String> {
            for nv in 4..=nv_max {
                ensure(k5_commit_at(nv, true, nv as u64).is_some(), || format!("nv={nv}: commit"))?;
                let (rows, cols, pad) = plan::ligero_shape(nv, Q, true);
                let pv = m::sample_b(rows * pad, 0x61 ^ nv as u64);
                let eq = m::sample_e(rows, 0x62 ^ nv as u64);
                let r = m::sample_e(cols + pad, 0x63 ^ nv as u64);
                ensure(crate::gpu1to1::a7::hook_pad_combine(&pv, rows, pad, &eq).is_some(), || "padcomb".into())?;
                ensure(crate::gpu1to1::a7::hook_mask_encode(&r, cols, 2 * cols).is_some(), || "mask".into())?;
            }
            let (_, o0, _) = slab::counts2();
            let big = k5_commit_at(nv_max + 2, true, 0x77);
            let (_, o1, _) = slab::counts2();
            let mut blk = None;
            flags::with_slab(false, || blk = k5_commit_at(nv_max + 2, true, 0x77));
            ensure(o1 == o0 + 1, || format!("over_plan moved by {}", o1 - o0))?;
            ensure(parts_equal(&big, &blk), || "over-plan commit differs from the block form".into())
        })();
    });
    let (cap, top, peak) = slab::usage().ok_or("no slab")?;
    let pb = slab::plan_bytes();
    let v = slab::verdict();
    slab::teardown_for_tests();
    out?;
    println!("[K2-R12] plan hw={hw} cap={cap} peak={peak} nv_max={nv_max}");
    ensure(cap == hw && pb == Some(hw), || format!("cap {cap} plan {pb:?} hw {hw}"))?;
    ensure(peak <= hw && peak > 0 && top == 0, || format!("peak {peak} top {top} hw {hw}"))?;
    ensure(v.is_ok(), || format!("verdict: {v:?}"))
}

/// Under `OverPlan::Fault` (v1) a commit past the plan still takes the
/// block path (same bytes), but the verdict is an error, so no proof is
/// written; a new setup clears it.
fn v1_over_plan_fault() -> Result<(), String> {
    let sh = toy_shape();
    let nv_max = plan::port_max_commit_vars(&sh);
    let hw = plan::port_plan(&sh).high_water()?;
    slab::teardown_for_tests();
    slab::setup_planned_as(hw, slab::OverPlan::Fault).map_err(|e| format!("setup: {e}"))?;
    let (f0, clean) = (slab::over_plan_fault(), slab::verdict());
    let mut out = Ok(());
    flags::with_slab(true, || {
        out = (|| -> Result<(), String> {
            ensure(k5_commit_at(nv_max, true, 0x81).is_some(), || "commit inside the plan".into())?;
            let inside = slab::verdict();
            let big = k5_commit_at(nv_max + 2, true, 0x82);
            let mut blk = None;
            flags::with_slab(false, || blk = k5_commit_at(nv_max + 2, true, 0x82));
            ensure(inside.is_ok(), || format!("a commit inside the plan is a fault: {inside:?}"))?;
            ensure(parts_equal(&big, &blk), || "over-plan commit differs from the block form".into())
        })();
    });
    let (f1, v) = (slab::over_plan_fault(), slab::verdict());
    slab::teardown_for_tests();
    let su = slab::setup_planned(hw);
    let again = slab::verdict();
    slab::teardown_for_tests();
    out?;
    println!("[K2-R12] v1 over-plan faults {f0} -> {f1} verdict_err={}", v.is_err());
    ensure(clean.is_ok(), || format!("verdict before any request: {clean:?}"))?;
    ensure(f1 == f0 + 1, || format!("over_plan_fault moved by {}", f1 - f0))?;
    ensure(v.is_err(), || "an over-plan request under v1 left the verdict Ok".into())?;
    ensure(su.is_ok() && again.is_ok(), || format!("a new setup did not clear the fault: {again:?}"))
}

#[cfg(feature = "gk_test")]
fn pinned(p: usize) -> Result<bool, String> {
    let mut o = 0i32;
    // SAFETY: `o` is a valid out pointer; a pointer query only.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_test_is_pinned(p as *const c_void, &mut o) };
    ensure(rc == 0, || format!("pointer query rc={rc}"))?;
    Ok(o == 1)
}

#[cfg(not(feature = "gk_test"))]
fn pinned(_p: usize) -> Result<bool, String> {
    Err("needs --features gk_test (the pointer query)".into())
}

/// R-12 (b0): device secret to the pinned store and back for each kind;
/// drop scrubs the block and the store reuses it; the cap refuses.
fn host_store_case() -> Result<(), String> {
    host_store::teardown();
    host_store::setup(None);
    let v = m::sample_e(5000, 0x71);
    let r = with_slab_of(16 << 20, || {
        let c = Stream::compute();
        let region = dev(slab::Region::open(c), "region")?;
        let res = (|| -> Result<(), String> {
            let sb = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "upload")?;
            let mut last = 0usize;
            for kind in [HKind::Message, HKind::Encoding, HKind::Pad] {
                let h = dev(HostSecret::from_device_on(&sb, kind, c), "to store")?;
                ensure(h.bytes() == v.len() * 16 && h.kind() == kind, || "entry size or kind".into())?;
                ensure(pinned(h.host_ptr())?, || "store entry is not pinned".into())?;
                let back = dev(h.upload_on::<E>(Origin::Stored, c), "from store")?;
                ensure(back.in_slab(), || "store upload is not in the slab".into())?;
                ensure(dev(back.download_on(c), "back")? == v, || format!("{kind:?} round trip"))?;
                back.release(c);
                ensure(h.upload_on::<B>(Origin::Stored, c).is_err(), || "a wrong element size passed".into())?;
                let p = h.host_ptr();
                drop(h);
                ensure(host_store::free_all_zero(), || "a dropped entry was not scrubbed".into())?;
                ensure(last == 0 || p == last, || "the store did not reuse the scrubbed block".into())?;
                last = p;
            }
            sb.release(c);
            Ok(())
        })();
        let closed = region.close();
        res?;
        dev(closed, "release")
    });
    let (_, _, reused, _) = host_store::counts();
    host_store::teardown();
    r?;
    ensure(reused >= 2, || format!("reused {reused}"))?;
    host_store::setup(Some(v.len() * 16 - 1));
    let over = HostSecret::from_host(&v, HKind::Pad);
    host_store::setup(None);
    ensure(matches!(over, Err(DevErr::OverCap { .. })), || "the store cap did not refuse".into())?;
    let (_, pinned_now, live, _) = host_store::usage();
    ensure(live == 0 && pinned_now == 0, || format!("store live {live} pinned {pinned_now} after teardown"))?;
    ensure(k2::xfer::slots_zero() != Some(false), || "slots not wiped".into())
}

/// R-12 (b0) pool: a released entry reads zero while its neighbours keep
/// their bytes; its range is reused; 1 registered chunk serves every entry;
/// teardown frees the chunk.
fn host_pool_case() -> Result<(), String> {
    host_store::teardown();
    host_store::setup(None);
    let (c0, a0, f0) = host_store::chunk_counts();
    let (_, _, r0, _) = host_store::counts();
    let read = |p: usize, n: usize| -> Vec<u8> {
        // SAFETY: `n` bytes of a store entry or a pool extent, both pinned and live.
        unsafe { std::slice::from_raw_parts(p as *const u8, n) }.to_vec()
    };
    let r = (|| -> Result<(), String> {
        let lens = [3001usize, 1 << 16, 5, (1 << 18) + 7, 4096, 777];
        let mut hs = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let v = m::sample_b(n, 0xA0 + i as u64);
            let h = dev(HostSecret::from_host(&v, HKind::Encoding), "put")?;
            ensure(pinned(h.host_ptr())?, || format!("entry {i} is not pinned"))?;
            let b = read(h.host_ptr(), h.bytes());
            ensure(b.iter().any(|&x| x != 0), || format!("entry {i} is all zero before the drop"))?;
            hs.push((Some(h), b));
        }
        let p3 = hs[3].0.as_ref().map_or(0, |h| h.host_ptr());
        for i in [1usize, 3, 4] {
            let h = hs[i].0.take().ok_or("entry taken twice")?;
            let (p, n) = (h.host_ptr(), h.bytes());
            drop(h);
            ensure(read(p, n).iter().all(|&x| x == 0), || format!("released entry {i} is not zero"))?;
            for (j, (h, b)) in hs.iter().enumerate() {
                if let Some(h) = h {
                    ensure(read(h.host_ptr(), h.bytes()) == *b, || format!("entry {j} changed at the release of {i}"))?;
                }
            }
        }
        ensure(host_store::free_all_zero(), || "a free extent is not zero".into())?;
        let again = dev(HostSecret::from_host(&m::sample_b(lens[3], 0xB3), HKind::Pad), "reput")?;
        ensure(again.host_ptr() == p3, || "best fit did not reuse the released range".into())?;
        drop(again);
        for _ in 0..64 {
            let v = m::sample_b(1 << 12, 0xC0);
            drop(dev(HostSecret::from_host(&v, HKind::Message), "churn")?);
        }
        drop(hs);
        ensure(host_store::free_all_zero(), || "a free extent is not zero after the churn".into())?;
        let (c1, a1, _) = host_store::chunk_counts();
        let (_, _, r1, _) = host_store::counts();
        println!("[K2-R12] pool chunks={} host_alloc={} reused={}", c1 - c0, a1 - a0, r1 - r0);
        ensure(c1 - c0 == 1, || format!("{} chunks for 71 entries", c1 - c0))?;
        ensure(a1 - a0 == 0, || "the chunk fell back to cudaHostAlloc (register path failed)".into())?;
        ensure(r1 - r0 == 70, || format!("reused {}", r1 - r0))
    })();
    host_store::teardown();
    let (_, pinned_now, live, _) = host_store::usage();
    let (_, _, f1) = host_store::chunk_counts();
    r?;
    ensure(live == 0 && pinned_now == 0, || format!("store live {live} pinned {pinned_now} after teardown"))?;
    ensure(f1 - f0 == 1, || format!("{} chunks freed at teardown", f1 - f0))
}

/// R-12 (b0) trim: frees the idle chunk, keeps the chunk of a live entry
/// with its bytes, does nothing on a rayon worker, and empties the pool.
fn host_pool_trim() -> Result<(), String> {
    host_store::teardown();
    host_store::setup(None);
    let (c0, _, f0) = host_store::chunk_counts();
    let r = (|| -> Result<(), String> {
        let small = m::sample_b(512, 0xD1);
        let a = dev(HostSecret::from_host(&small, HKind::Pad), "small")?;
        // SAFETY: `a` is a live entry of `a.bytes()` pinned bytes.
        let read_a = || unsafe { std::slice::from_raw_parts(a.host_ptr() as *const u8, a.bytes()) }.to_vec();
        let a0 = read_a();
        ensure(a0.iter().any(|&x| x != 0), || "the small entry is all zero".into())?;
        let (_, p1, ..) = host_store::usage();
        // Past the first chunk's room: a second chunk of its own.
        let big = dev(HostSecret::from_host(&m::sample_b((p1 / 8) + 1, 0xD2), HKind::Encoding), "big")?;
        let (_, p2, ..) = host_store::usage();
        ensure(host_store::chunk_counts().0 - c0 == 2 && p2 > p1, || format!("pinned {p1} then {p2}"))?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
        drop(big);
        ensure(pool.install(host_store::trim) == 0, || "trim ran on a rayon worker".into())?;
        ensure(host_store::usage().1 == p2, || "a worker trim changed the pool".into())?;
        ensure(host_store::trim() == 1, || "trim did not free the idle chunk".into())?;
        let (_, p3, live, _) = host_store::usage();
        ensure(p3 == p1, || format!("pinned {p3} after trim, want {p1}"))?;
        ensure(live == a.bytes(), || format!("live {live} after trim"))?;
        ensure(read_a() == a0, || "trim changed a live entry".into())?;
        ensure(host_store::trim() == 0, || "a 2nd trim freed the chunk of a live entry".into())?;
        drop(a);
        ensure(host_store::trim() == 1 && host_store::usage().1 == 0, || "the last chunk stayed".into())?;
        let (_, _, f1) = host_store::chunk_counts();
        println!("[K2-R12] trim chunks_freed={} pinned_before={p2} kept={p1}", f1 - f0);
        ensure(f1 - f0 == 2, || format!("{} chunks freed", f1 - f0))
    })();
    host_store::teardown();
    r
}

/// R-12 (b0): a panic inside `Held::fill` scrubs the half-written entry and
/// gives it back (live and mismatched unchanged); a fill of the same size
/// then reuses the range.
fn held_fill_panic() -> Result<(), String> {
    use crate::gpu1to1::k2::host_store::Held;
    host_store::teardown();
    host_store::setup(None);
    let v = m::sample_b(5000, 0x93);
    let n = v.len() * std::mem::size_of::<B>();
    let r = (|| -> Result<(), String> {
        let (_, _, live0, _) = host_store::usage();
        let m0 = k2::priv_counts().2;
        let at = std::cell::Cell::new(0usize);
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Held::<B>::fill(v.len(), HKind::Encoding, |d| {
                at.set(d.as_ptr() as usize);
                for (d, &x) in d.iter_mut().zip(&v).take(v.len() / 2) {
                    d.write(x);
                }
                panic!("planted panic inside Held::fill");
            })
        }));
        std::panic::set_hook(hook);
        ensure(caught.is_err(), || "the planted panic did not unwind".into())?;
        let p = at.get();
        ensure(p != 0, || "the closure did not run".into())?;
        // SAFETY: the given-back range of a chunk the pool still maps.
        let b = unsafe { std::slice::from_raw_parts(p as *const u8, n) };
        ensure(b.iter().all(|&x| x == 0), || "the panicked entry is not zero".into())?;
        ensure(host_store::free_all_zero(), || "a free extent is not zero".into())?;
        let (_, _, live1, _) = host_store::usage();
        ensure(live1 == live0, || format!("live {live1} != {live0}: the block was not given back"))?;
        ensure(k2::priv_counts().2 == m0, || "mismatched moved (a bad give)".into())?;
        let ok = dev(
            Held::<B>::fill(v.len(), HKind::Encoding, |d| {
                for (d, &x) in d.iter_mut().zip(&v) {
                    d.write(x);
                }
                Ok(())
            }),
            "refill",
        )?;
        ensure(ok.as_ptr() as usize == p && ok == v, || "the refill did not reuse the range".into())?;
        println!("[K2-R12] fill panic: entry of {n} B zero and given back, range reused");
        Ok(())
    })();
    host_store::teardown();
    r
}

/// True if `/proc/self/smaps` areas cover `[p, p + n)` and each has the
/// `dc` (MADV_DONTFORK) and `dd` (MADV_DONTDUMP) flags.
#[cfg(feature = "gk_test")]
fn advised(p: usize, n: usize) -> Result<bool, String> {
    let s = std::fs::read_to_string("/proc/self/smaps").map_err(|e| format!("smaps: {e}"))?;
    let (lo, hi) = (p, p + n);
    let (mut cur, mut covered, mut ok) = (None, 0usize, true);
    for line in s.lines() {
        if let Some(f) = line.strip_prefix("VmFlags:") {
            if let Some((a, b)) = cur.take() {
                let f: Vec<&str> = f.split_whitespace().collect();
                ok &= f.contains(&"dc") && f.contains(&"dd");
                covered += usize::min(b, hi) - usize::max(a, lo);
            }
            continue;
        }
        let range = line.split(' ').next().and_then(|r| r.split_once('-'));
        if let Some((a, b)) = range.and_then(|(a, b)| Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?))) {
            cur = (a < hi && b > lo).then_some((a, b));
        }
    }
    Ok(ok && covered == n)
}

/// R-12 (b0) Y3: a registered chunk and the `cudaHostAlloc` fallback chunk
/// (map forced to fail) both carry `dc` and `dd`; a fallback whose advice
/// fails is refused by name, counted, and leaves no chunk.
#[cfg(feature = "gk_test")]
fn host_fallback_advice() -> Result<(), String> {
    host_store::teardown();
    host_store::setup(None);
    let v = m::sample_b(3001, 0xE1);
    let r = (|| -> Result<(), String> {
        let (c0, a0, _) = host_store::chunk_counts();
        let h = dev(HostSecret::from_host(&v, HKind::Pad), "registered")?;
        ensure(host_store::chunk_counts().1 == a0, || "the first chunk was not registered".into())?;
        ensure(advised(h.host_ptr(), h.bytes())?, || "registered chunk lacks dc or dd".into())?;
        drop(h);
        host_store::teardown();
        force(10);
        let h = HostSecret::from_host(&v, HKind::Pad);
        force(0);
        let h = dev(h, "fallback")?;
        let (c1, a1, _) = host_store::chunk_counts();
        ensure(c1 - c0 == 2 && a1 - a0 == 1, || format!("chunks +{} host_alloc +{}", c1 - c0, a1 - a0))?;
        ensure(pinned(h.host_ptr())?, || "the fallback entry is not pinned".into())?;
        ensure(advised(h.host_ptr(), h.bytes())?, || "fallback chunk lacks dc or dd".into())?;
        drop(h);
        host_store::teardown();
        let e0 = host_store::advise_refusals();
        force(11);
        let bad = HostSecret::from_host(&v, HKind::Pad);
        force(0);
        let named = matches!(&bad, Err(DevErr::Cuda { at, .. }) if at.contains("MADV_DONTFORK"));
        ensure(named, || format!("advice failure not refused by name: {:?}", bad.as_ref().map(|h| h.bytes())))?;
        let (c2, a2, _) = host_store::chunk_counts();
        ensure(c2 == c1 && a2 == a1, || "a refused chunk was counted as made".into())?;
        ensure(host_store::advise_refusals() == e0 + 1, || "the refusal was not counted".into())?;
        let (_, pinned_now, live, _) = host_store::usage();
        ensure(pinned_now == 0 && live == 0, || format!("pinned {pinned_now} live {live} after a refusal"))?;
        println!("[K2-R12] fallback chunk advised (dc dd), forced advice failure refused by name");
        pin_call_passes()
    })();
    force(0);
    host_store::teardown();
    r
}

#[cfg(not(feature = "gk_test"))]
fn host_fallback_advice() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// R-12 (d): both xfer staging slots carry `dc` and `dd`; a forced advice
/// failure at either slot is refused by name, counted, and keeps no slot;
/// the next transfer makes advised slots, equals the pin and wipes them.
#[cfg(feature = "gk_test")]
fn xfer_slots_advice() -> Result<(), String> {
    use k2::xfer::{SLOT_BYTES, slot_addrs, slots_for_tests};
    let advised_pinned = |s: [usize; 2], what: &str| -> Result<(), String> {
        for (k, &p) in s.iter().enumerate() {
            ensure(pinned(p)?, || format!("{what}: slot {k} is not pinned"))?;
            ensure(advised(p, SLOT_BYTES)?, || format!("{what}: slot {k} lacks dc or dd"))?;
        }
        Ok(())
    };
    let r = (|| -> Result<(), String> {
        k2::xfer::free_slots_for_tests();
        advised_pinned(dev(slots_for_tests(), "slots")?, "fresh")?;
        for k in 0..2 {
            k2::xfer::free_slots_for_tests();
            let e0 = k2::xfer::advise_refusals();
            // SAFETY: a test setter of 2 statics in k2_arena.cu.
            unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail_skip(11, k) };
            let bad = slots_for_tests();
            force(0);
            let named = matches!(&bad, Err(DevErr::Cuda { at, .. }) if at.contains("MADV_DONTFORK"));
            ensure(named, || format!("slot {k}: advice failure not refused by name: {bad:?}"))?;
            ensure(slot_addrs().is_none(), || format!("slot {k}: a slot was kept after the refusal"))?;
            ensure(k2::xfer::advise_refusals() == e0 + 1, || format!("slot {k}: refusal not counted"))?;
            pin_call_passes().map_err(|e| format!("slot {k}: {e}"))?;
        }
        let n = (1 << 21) + 5;
        let raw = le_u64(&ek::ElemTy::B.host_bytes(n, Fill::Rand, 13));
        let g = crate::gpu_ntt::GpuMatrix::register(&raw).ok_or("pin register")?;
        let pin = crate::backend::conv_from_u64(g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?);
        let tw = k2::hook_materialize(&g, n).ok_or("materialize after the refusals: None")?;
        ensure(tw == pin, || "materialize after the refusals differs from the pin".into())?;
        let s = slot_addrs().ok_or("no slot after a transfer")?;
        advised_pinned(s, "after a transfer")?;
        slots_wiped("after a transfer")?;
        println!("[K2-R12] xfer slots advised (dc dd); forced advice failure at slot 0 and 1 refused by name");
        Ok(())
    })();
    force(0);
    r
}

#[cfg(not(feature = "gk_test"))]
fn xfer_slots_advice() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

#[cfg(feature = "gk_test")]
unsafe extern "C" {
    fn zkml_xfer_staged(h2d: i32, d: *mut u64, h: *mut u64, bytes: usize, chunk: usize) -> i32;
    fn zkml_xfer_force_failure(mode: i32);
    fn zkml_xfer_counters(staged_bytes: *mut u64, fallbacks: *mut u64);
    fn zkml_xfer_pool_is_zero() -> i32;
    fn zkml_xfer_advise_refusals() -> u64;
    fn zkml_xfer_pool_span(p: *mut *mut c_void, bytes: *mut usize);
    fn zkml_xfer_d2h(h: *mut c_void, d: *const c_void, bytes: usize) -> i32;
}

/// R-12 (d), the port's staging pool (`cuda/host_xfer.cu`): it carries `dc`
/// and `dd`; a forced advice failure is refused (rc -4, counted, no pool
/// kept) and the public copy falls back to the pageable path with the same
/// bytes; cleared, the staged path makes an advised pool again.
#[cfg(feature = "gk_test")]
fn pin_pool_advice() -> Result<(), String> {
    const MIB: usize = 1 << 20;
    let span = || {
        let (mut p, mut b) = (std::ptr::null_mut(), 0usize);
        // SAFETY: valid out pointers; a read of 2 statics under their lock.
        unsafe { zkml_xfer_pool_span(&mut p, &mut b) };
        (p as usize, b)
    };
    let counters = || {
        let (mut s, mut f) = (0u64, 0u64);
        // SAFETY: valid out pointers.
        unsafe { zkml_xfer_counters(&mut s, &mut f) };
        (s, f)
    };
    let n = (1usize << 20) + 3;
    let v: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % m::P).collect();
    let g = crate::gpu_ntt::GpuMatrix::register(&v).ok_or("pin register")?;
    let d = g.dev_ptr() as *mut u64;
    let staged = |what: &str| -> Result<i32, String> {
        let mut out = vec![0u64; n];
        // SAFETY: `d` holds `n` u64 on the device, `out` `n` on the host.
        let rc = unsafe { zkml_xfer_staged(0, d, out.as_mut_ptr(), n * 8, MIB) };
        ensure(rc != 0 || out == v, || format!("{what}: staged bytes differ"))?;
        Ok(rc)
    };
    let r = (|| -> Result<(), String> {
        ensure(staged("fresh")? == 0, || "fresh: staged copy failed".into())?;
        let (p, b) = span();
        ensure(p != 0 && b > 0, || "no staging pool after a staged copy".into())?;
        ensure(pinned(p)?, || "the staging pool is not pinned".into())?;
        ensure(advised(p, b)?, || "the staging pool lacks dc or dd".into())?;
        // SAFETY: a query of the wiped pool under its lock.
        ensure(unsafe { zkml_xfer_pool_is_zero() } == 1, || "staging not wiped".into())?;
        // SAFETY: a read of a static in host_xfer.cu.
        let e0 = unsafe { zkml_xfer_advise_refusals() };
        // SAFETY: test setters of statics in host_xfer.cu; floor 1 so the
        // public entry below tries the staged path first.
        unsafe {
            zkml_xfer_set_floors(1, 1);
            zkml_xfer_force_failure(3);
        }
        let rc = staged("forced");
        let kept = span();
        let (_, f0) = counters();
        let mut out = vec![0u64; n];
        // SAFETY: as `staged`; the public entry takes the pageable copy.
        let pub_rc = unsafe { zkml_xfer_d2h(out.as_mut_ptr() as *mut c_void, d as *const c_void, n * 8) };
        let (_, f1) = counters();
        // SAFETY: test setters of statics in host_xfer.cu.
        unsafe {
            zkml_xfer_force_failure(0);
            zkml_xfer_set_floors(usize::MAX, usize::MAX);
        }
        ensure(rc? == -4, || "forced advice failure: not refused with rc -4".into())?;
        ensure(kept == (0, 0), || format!("a refused pool was kept: {kept:?}"))?;
        // SAFETY: a read of a static.
        let e1 = unsafe { zkml_xfer_advise_refusals() };
        ensure(e1 == e0 + 2, || format!("refusals {e0} -> {e1}, want +2"))?;
        ensure(pub_rc == 0 && out == v, || "the pageable fallback differs".into())?;
        ensure(f1 == f0 + 1, || "the public copy did not count its fallback".into())?;
        pin_call_passes()?;
        ensure(staged("cleared")? == 0, || "cleared: staged copy failed".into())?;
        let (p, b) = span();
        ensure(p != 0 && advised(p, b)?, || "the new staging pool lacks dc or dd".into())?;
        println!("[K2-R12] pin staging pool advised (dc dd), {b} B; forced advice failure refused (rc -4), pageable copy equal");
        Ok(())
    })();
    // SAFETY: test setters of statics in host_xfer.cu.
    unsafe {
        zkml_xfer_force_failure(0);
        zkml_xfer_set_floors(usize::MAX, usize::MAX);
    }
    r
}

#[cfg(not(feature = "gk_test"))]
fn pin_pool_advice() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// `f` with the panic message muted; `Err` if it unwound.
fn quiet_unwind<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(hook);
    r
}

/// R-12 (d): a panic in the ring's closure (d2h `put`, h2d `fill`) after the
/// slots took bytes, with a copy in flight, still wipes both slots and frees
/// the slot lock; the next transfer round-trips and wipes again.
fn xfer_ring_panic() -> Result<(), String> {
    use k2::xfer::{d2h_ring, h2d_ring};
    const MIB: usize = 1 << 20;
    let c = Stream::compute();
    let n = 5 * MIB / 8 + 3;
    let mut bytes = vec![0u8; n * 8];
    for (i, b) in bytes.chunks_exact_mut(8).enumerate() {
        b.copy_from_slice(&((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1).to_le_bytes());
    }
    let d = dev(DevBuf::<B>::alloc(n, Class::Work), "alloc")?;
    dev(k2::h2d_bytes_on(d.ptr() as *mut c_void, &bytes, c), "h2d")?;
    let m0 = k2::priv_counts().2;
    let seen = std::cell::Cell::new(0usize);
    let down = quiet_unwind(|| {
        d2h_ring(d.ptr() as *const u8, n * 8, MIB, c, |off, b| {
            seen.set(seen.get() + b.iter().filter(|&&x| x != 0).count());
            if off >= MIB {
                panic!("planted panic in the d2h put");
            }
            Ok(())
        })
    });
    ensure(down.is_err(), || "d2h: the planted panic did not unwind".into())?;
    ensure(seen.get() > MIB, || format!("d2h: the slots held {} nonzero bytes", seen.get()))?;
    ensure(k2::xfer::slots_zero() == Some(true), || "d2h panic: a slot was not wiped".into())?;
    let fills = std::cell::Cell::new(0usize);
    let up = quiet_unwind(|| {
        h2d_ring(d.ptr() as *mut u8, n * 8, MIB, c, |off, b| {
            b.fill(0xA5);
            fills.set(fills.get() + 1);
            if off >= 2 * MIB {
                panic!("planted panic in the h2d fill");
            }
            Ok(())
        })
    });
    ensure(up.is_err(), || "h2d: the planted panic did not unwind".into())?;
    ensure(fills.get() == 3, || format!("h2d: {} fills, want 3", fills.get()))?;
    ensure(k2::xfer::slots_zero() == Some(true), || "h2d panic: a slot was not wiped".into())?;
    dev(k2::h2d_bytes_on(d.ptr() as *mut c_void, &bytes, c), "h2d after the panics")?;
    let mut back = vec![0u8; bytes.len()];
    dev(k2::d2h_bytes_on(&mut back, d.ptr() as *const c_void, c), "d2h after the panics")?;
    ensure(back == bytes, || "the round trip after the panics differs".into())?;
    ensure(k2::xfer::slots_zero() == Some(true), || "after the round trip: a slot was not wiped".into())?;
    ensure(k2::priv_counts().2 == m0, || "mismatched moved".into())?;
    println!("[K2-R12] xfer ring panic: d2h put and h2d fill unwound, both slots zero, lock free");
    Ok(())
}

#[cfg(feature = "gk_test")]
static SPILL_SEEN: std::sync::Mutex<Vec<(usize, usize, bool)>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "gk_test")]
fn spill_probe(b: &[u8]) {
    let z = b.iter().all(|&x| x == 0);
    SPILL_SEEN.lock().unwrap_or_else(|p| p.into_inner()).push((b.as_ptr() as usize, b.len(), z));
}

#[cfg(feature = "gk_test")]
fn spill_seen() -> Vec<(usize, usize, bool)> {
    std::mem::take(&mut *SPILL_SEEN.lock().unwrap_or_else(|p| p.into_inner()))
}

/// R-12 (b0) Y2: with the store on, a forced advice refusal leaves the
/// secret in a `Vec` with the source bytes (both gate modes); heap_err and
/// the refusal are counted, gate mode counts 1 mismatch, and drop scrubs
/// the `Vec` before it is freed. With the store off the `Vec` is the pin's.
#[cfg(feature = "gk_test")]
fn held_store_refusal() -> Result<(), String> {
    use crate::gpu1to1::k2::host_store::{Held, SPILL_HOOK};
    let set_hook = |f: Option<fn(&[u8])>| *SPILL_HOOK.lock().unwrap_or_else(|p| p.into_inner()) = f;
    host_store::teardown();
    host_store::setup(None);
    set_hook(Some(spill_probe));
    spill_seen();
    let v = m::sample_b(3001, 0xE5);
    let n = v.len() * std::mem::size_of::<B>();
    let r = (|| -> Result<(), String> {
        ensure(v.iter().any(|x| m::limb(*x) != 0), || "the source is all zero".into())?;
        let mut off = None;
        flags::with_slab(false, || off = Some(Held::store(v.clone(), HKind::Encoding)));
        let off = off.ok_or("no value")?;
        ensure(!off.is_pinned() && off == v, || "store off: not the plain Vec".into())?;
        drop(off);
        ensure(spill_seen().is_empty(), || "store off: the plain Vec took the spill drop".into())?;
        let mut out = Ok(());
        flags::with(Wp::K2, true, || {
            out = with_slab_of(1 << 20, || {
                (|| -> Result<(), String> {
                    let (_, pinned0, _, _) = host_store::usage();
                    ensure(pinned0 == 0, || format!("{pinned0} B pinned before the refusal"))?;
                    let (_, _, x0) = host_store::held_counts();
                    let (m0, e0) = (k2::priv_counts().2, host_store::advise_refusals());
                    force(11);
                    let h = Held::store(v.clone(), HKind::Encoding);
                    force(0);
                    let (_, _, x1) = host_store::held_counts();
                    let dm = k2::priv_counts().2 - m0;
                    ensure(host_store::advise_refusals() == e0 + 1, || "the advice refusal was not counted".into())?;
                    ensure(x1 == x0 + 1, || format!("heap_err {x0} -> {x1}, want +1"))?;
                    ensure(dm == u64::from(gate()), || format!("mismatched +{dm} with gate mode {}", gate()))?;
                    ensure(!h.is_pinned() && h.kind().is_none() && h == v, || "refused: not the source bytes".into())?;
                    let p = h.as_ptr() as usize;
                    drop(h);
                    let s = spill_seen();
                    ensure(s == vec![(p, n, true)], || format!("spill drop {s:?}, want [({p:#x}, {n}, true)]"))?;
                    let (_, pinned1, live1, _) = host_store::usage();
                    ensure(pinned1 == 0 && live1 == 0, || format!("pinned {pinned1} live {live1} after the refusal"))?;
                    let ok = Held::store(v.clone(), HKind::Encoding);
                    ensure(ok.is_pinned() && ok == v, || "the store after the refusal".into())?;
                    drop(ok);
                    ensure(spill_seen().is_empty(), || "a store entry took the spill drop".into())?;
                    ensure(k2::priv_counts().2 - m0 == dm, || "mismatched moved after the refusal".into())
                })()
            });
        });
        out?;
        println!("[K2-R12] Held::store refusal: Vec equal to the source, heap_err +1, mismatched +{} (gate {}), scrubbed at drop", u64::from(gate()), gate());
        Ok(())
    })();
    force(0);
    set_hook(None);
    host_store::teardown();
    r
}

#[cfg(not(feature = "gk_test"))]
fn held_store_refusal() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// R-12 (b0): `Held` with the slab on is a pinned store entry equal to its
/// source; the message leaves the mirror; drop scrubs and the block is
/// reused; a failed fill gives a scrubbed block back. Off or no slab: a `Vec`.
fn held_case() -> Result<(), String> {
    use crate::gpu1to1::k2::host_store::Held;
    host_store::teardown();
    host_store::setup(None);
    let v = m::sample_b(3001, 0x91);
    let r = (|| -> Result<(), String> {
        let mut off = None;
        flags::with_slab(false, || off = Some(Held::store(v.clone(), HKind::Message)));
        let off = off.ok_or("no value")?;
        ensure(!off.is_pinned() && off == v, || "flag off: not the plain Vec".into())?;
        let (h0, ..) = host_store::held_counts();
        let mut out = Ok(());
        let mut no_slab = None;
        slab::teardown_for_tests();
        flags::with_slab(true, || no_slab = Some(Held::store(v.clone(), HKind::Pad)));
        ensure(no_slab.is_some_and(|h| !h.is_pinned()), || "no slab: the store was on".into())?;
        flags::with(Wp::K2, true, || {
            out = with_slab_of(1 << 20, || {
                (|| -> Result<(), String> {
                    let src = v.clone();
                    let _view = dev(mirror::view_or_upload(&src), "mirror upload")?;
                    let e0 = mirror::entries();
                    let msg = Held::store(src, HKind::Message);
                    ensure(mirror::entries() + 1 == e0, || "the message stayed in the mirror".into())?;
                    ensure(msg.is_pinned() && msg == v && msg.kind() == Some(HKind::Message), || "msg entry".into())?;
                    ensure(pinned(msg.as_ptr() as usize)?, || "msg entry is not pinned".into())?;
                    ensure(msg.iter().zip(&msg).all(|(a, b)| a == b), || "iter".into())?;
                    let p = msg.as_ptr() as usize;
                    drop(msg);
                    ensure(host_store::free_all_zero(), || "a dropped entry was not scrubbed".into())?;
                    let pad = Held::store(v.clone(), HKind::Pad);
                    ensure(pad.as_ptr() as usize == p, || "the scrubbed block was not reused".into())?;
                    drop(pad);
                    let (_, _, live0, _) = host_store::usage();
                    let bad = Held::<B>::fill(v.len(), HKind::Encoding, |d| {
                        d[0].write(v[0]);
                        Err(DevErr::Shape("planted"))
                    });
                    let (_, _, live1, _) = host_store::usage();
                    ensure(bad.is_err() && live1 == live0, || "a failed fill kept its block".into())?;
                    ensure(host_store::free_all_zero(), || "a failed fill was not scrubbed".into())?;
                    let enc = dev(
                        Held::<B>::fill(v.len(), HKind::Encoding, |d| {
                            for (d, &x) in d.iter_mut().zip(&v) {
                                d.write(x);
                            }
                            Ok(())
                        }),
                        "fill",
                    )?;
                    ensure(enc.is_pinned() && enc == v, || "fill entry".into())
                })()
            });
        });
        out?;
        let (h1, hw, hx) = host_store::held_counts();
        println!("[K2-R12] held entries made {} heap_worker={hw} heap_err={hx}", h1 - h0);
        ensure(h1 - h0 == 3, || format!("held entries made {}", h1 - h0))
    })();
    host_store::teardown();
    r
}

/// R-12 (b0): with the slab on a Ligero prover state (K5 parts and the
/// CPU commit) keeps its message, pad and codeword in the pinned store, with
/// the flag-off root; its drop scrubs them all.
fn state_in_store() -> Result<(), String> {
    use crate::hash_pcs::{self as hp, LigeroPcs};
    host_store::teardown();
    host_store::setup(None);
    let pcs = LigeroPcs::shipped();
    let r = (|| -> Result<(), String> {
        for (nv, hiding) in [(9usize, true), (12, false), (13, true)] {
            let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
            let (cols, rows) = (1usize << lc, 1usize << (nv - lc));
            let pc = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hiding);
            let evals = m::sample_b(rows * cols, 0x61 + nv as u64);
            let padv = m::sample_b(rows * pc, 0x62 + nv as u64);
            let mut off = None;
            flags::with_slab(false, || {
                off = crate::gpu1to1::k5::hook_commit(&evals, &padv, pc, rows, cols, 2 * cols, false, false)
                    .map(|pt| hp::state_from_parts(evals.clone(), padv.clone(), pc, false, pt, rows, cols, 2 * cols))
            });
            let (s_off, c_off) = off.ok_or_else(|| format!("nv={nv}: flag-off commit fell back"))?;
            ensure(s_off.held_for_test() == [false; 3], || format!("nv={nv}: flag off is in the store"))?;
            let cpu = hp::commit_owned_given_pad(&pcs, evals.clone(), nv, padv.clone(), pc, false);
            ensure(cpu.1.root == c_off.root, || format!("nv={nv}: CPU root differs"))?;
            with_slab_of(64 << 20, || {
                let pt = crate::gpu1to1::k5::hook_commit(&evals, &padv, pc, rows, cols, 2 * cols, false, false)
                    .ok_or("slab commit fell back")?;
                ensure(pt.encoded_col.is_pinned(), || "K5 columns are not in the store".into())?;
                let (st, c) = hp::state_from_parts(evals.clone(), padv.clone(), pc, false, pt, rows, cols, 2 * cols);
                ensure(c.root == c_off.root && c.hide == c_off.hide, || "root differs".into())?;
                ensure(st.held_for_test() == [true, pc > 0, true], || format!("held {:?}", st.held_for_test()))?;
                ensure(st.msg() == &evals[..], || "message differs".into())?;
                let (cs, cc) = hp::commit_owned_given_pad(&pcs, evals.clone(), nv, padv.clone(), pc, false);
                ensure(cc.root == c_off.root, || "CPU root with the store differs".into())?;
                ensure(cs.held_for_test() == [true, pc > 0, true], || format!("CPU held {:?}", cs.held_for_test()))?;
                drop((st, cs));
                ensure(host_store::free_all_zero(), || "a state drop left store bytes".into())
            })
            .map_err(|e| format!("nv={nv} hiding={hiding}: {e}"))?;
        }
        let (_, _, live, _) = host_store::usage();
        ensure(live == 0, || format!("store live {live} after the states dropped"))
    })();
    host_store::teardown();
    r
}

/// R-12 (c): the K5 slab commit runs on the stream it is given (stream 0,
/// the compute stream, a fresh stream) with the block form's bytes, its
/// region scrubbed on that stream, and no poison in any download.
fn k5_slab_streams() -> Result<(), String> {
    let streams = [Stream::main(), Stream::compute(), fresh_stream()];
    for (nv, hiding) in [(9usize, true), (12, false), (14, true)] {
        let (rows, cols, pc) = plan::ligero_shape(nv, Q, hiding);
        let evals = m::sample_b(rows * cols, 0x70 + nv as u64);
        let padv = m::sample_b(rows * pc, 0x71 + nv as u64);
        let k5c = |s: Stream| {
            crate::gpu1to1::k5::commit_o(&evals, &padv, pc, rows, cols, 2 * cols, false, Origin::Seeded, s)
        };
        let mut off = None;
        flags::with_slab(false, || off = Some(k5c(Stream::main())));
        let off = dev(off.ok_or("no value")?, "block commit")?;
        ensure(!off.encoded_col.is_pinned(), || "flag off: columns are pinned".into())?;
        for &s in &streams {
            slab::TEST_POISON.store(true, std::sync::atomic::Ordering::Relaxed);
            let r = with_slab_of(64 << 20, || {
                let (a0, r0, .., p0) = slab::counts();
                let on = dev(k5c(s), "slab commit")?;
                let (a1, r1, .., p1) = slab::counts();
                ensure(a1 - a0 == if pc > 0 { 3 } else { 2 } && r1 - r0 == 1, || "slab path did not run".into())?;
                ensure(p1 == p0, || format!("{} poison words in a download", p1 - p0))?;
                ensure(on.levels == off.levels && on.encoded_col == off.encoded_col, || "bytes differ".into())?;
                ensure(on.encoded_col.is_pinned(), || "columns are not in the store".into())?;
                dev(s.sync(), "stream sync")
            });
            slab::TEST_POISON.store(false, std::sync::atomic::Ordering::Relaxed);
            r.map_err(|e| format!("nv={nv} hiding={hiding} stream main={}: {e}", s.is_main()))?;
        }
    }
    println!("[K2-R12] k5 slab commit on 3 streams equals the block form");
    Ok(())
}

#[cfg(feature = "gk_test")]
fn fresh_stream() -> Stream {
    Stream::fresh_for_tests()
}

#[cfg(not(feature = "gk_test"))]
fn fresh_stream() -> Stream {
    Stream::compute()
}

#[cfg(feature = "gk_test")]
mod cap {
    use super::{Stream, ensure};
    use crate::gpu1to1::k2_ffi as f;
    use std::ffi::c_void;

    pub const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    pub const K2: u64 = 0xc2b2_ae3d_27d4_eb4f;

    pub fn mix(dst: *const u64, src: *const u64, n: usize, k: u64, s: Stream) -> Result<(), String> {
        // SAFETY: both blocks hold `n` u64; a test kernel on `s`.
        let rc = unsafe { f::zkml_1to1_k2_test_mix(dst as *mut c_void, src as *const c_void, n, k, s.raw()) };
        ensure(rc == 0, || format!("mix rc={rc}"))
    }
    pub fn zero(dst: *const u64, n: usize, s: Stream) -> Result<(), String> {
        // SAFETY: `dst` holds `n` u64.
        let rc = unsafe { f::zkml_1to1_k2_memset_async(dst as *mut c_void, 0, n * 8, s.raw()) };
        ensure(rc == 0, || format!("zero rc={rc}"))
    }
    /// Captures `body` on `s` and instantiates it; the capture must stay valid.
    pub fn capture(s: Stream, body: impl FnOnce() -> Result<(), String>) -> Result<usize, String> {
        // SAFETY: `s` is a non-blocking stream.
        let rc = unsafe { f::zkml_1to1_k2_test_capture_begin(s.raw()) };
        ensure(rc == 0, || format!("capture begin rc={rc}"))?;
        let b = body();
        let mut x: *mut c_void = std::ptr::null_mut();
        // SAFETY: `x` is a valid out pointer.
        let rc = unsafe { f::zkml_1to1_k2_test_capture_end(s.raw(), &mut x) };
        b?;
        ensure(rc == 0 && !x.is_null(), || format!("capture end or instantiate rc={rc} (capture broken)"))?;
        Ok(x as usize)
    }
    pub fn launch(x: usize, s: Stream) -> Result<(), String> {
        // SAFETY: `x` is an instantiated graph.
        let rc = unsafe { f::zkml_1to1_k2_test_graph_launch(x as *mut c_void, s.raw()) };
        ensure(rc == 0, || format!("graph launch rc={rc}"))
    }
    pub fn destroy(x: usize) {
        // SAFETY: `x` is an instantiated graph, destroyed once.
        let _ = unsafe { f::zkml_1to1_k2_test_graph_destroy(x as *mut c_void) };
    }
}

/// Two replays of `x` on `s` (output zeroed before each) equal `want`.
#[cfg(feature = "gk_test")]
fn replay_twice(x: usize, s: Stream, outs: &[(&DevBuf<u64>, &Vec<u64>)]) -> Result<(), String> {
    for rep in 0..2 {
        for (o, _) in outs {
            cap::zero(o.ptr(), o.len(), s)?;
        }
        cap::launch(x, s)?;
        dev(s.sync(), "sync")?;
        for (i, (o, want)) in outs.iter().enumerate() {
            let got = dev(o.download_on(s), "replay download")?;
            ensure(&got == *want, || format!("replay {rep} output {i} differs from the eager run"))?;
        }
    }
    Ok(())
}

/// Pattern 1: a kernel reads a slab secret on its home stream inside a
/// capture; capture, replay twice, compare bytes with the eager run.
#[cfg(feature = "gk_test")]
fn cap_slab_read() -> Result<(), String> {
    with_slab_of(16 << 20, || {
        let c = Stream::fresh_for_tests();
        let v = m::sample_e(1 << 14, 0x81);
        let n = 2 * v.len();
        let region = dev(slab::Region::open(c), "region")?;
        let res = (|| -> Result<(), String> {
            let sp = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "upload")?;
            let src = dev(sp.as_dev_on(c), "reader")?.ptr();
            let out = dev(DevBuf::<u64>::alloc(n, Class::Work), "out")?;
            cap::mix(out.ptr(), src, n, cap::K1, c)?;
            dev(c.sync(), "eager sync")?;
            let want = dev(out.download_on(c), "eager")?;
            let x = cap::capture(c, || cap::mix(out.ptr(), src, n, cap::K1, c))?;
            let r = replay_twice(x, c, &[(&out, &want)]);
            cap::destroy(x);
            sp.release(c);
            r
        })();
        let closed = region.close();
        res?;
        dev(closed, "release")
    })
}

/// Pattern 2: fork and join inside the capture: stream `b` reads the slab
/// secret written on `a` (reader recorded before the capture), `a` reads it
/// too; the release on `a` waits for `b`.
#[cfg(feature = "gk_test")]
fn cap_fork_join() -> Result<(), String> {
    with_slab_of(16 << 20, || {
        let (a, b) = (Stream::fresh_for_tests(), Stream::fresh_for_tests());
        let v = m::sample_e(1 << 14, 0x82);
        let n = 2 * v.len();
        let region = dev(slab::Region::open(a), "region")?;
        let res = (|| -> Result<(), String> {
            let sp = dev(SecretBuf::upload_on(&v, Origin::Fresh, a), "upload")?;
            let src = dev(sp.as_dev_on(b), "reader b")?.ptr();
            dev(sp.as_dev_on(a), "reader a")?;
            let o1 = dev(DevBuf::<u64>::alloc(n, Class::Work), "o1")?;
            let o2 = dev(DevBuf::<u64>::alloc(n, Class::Work), "o2")?;
            let body = || -> Result<(), String> {
                dev(b.wait_for(a), "fork")?;
                cap::mix(o1.ptr(), src, n, cap::K1, b)?;
                cap::mix(o2.ptr(), src, n, cap::K2, a)?;
                dev(a.wait_for(b), "join")
            };
            body()?;
            dev(a.sync(), "eager sync")?;
            let (w1, w2) = (dev(o1.download_on(a), "e1")?, dev(o2.download_on(a), "e2")?);
            let x = cap::capture(a, body)?;
            let r = replay_twice(x, a, &[(&o1, &w1), (&o2, &w2)]);
            cap::destroy(x);
            ensure(sp.reader_count() == 2, || "readers not recorded".into())?;
            sp.release(a);
            r
        })();
        let closed = region.close();
        res?;
        dev(closed, "release")
    })
}

/// Pattern 3 (one graph per layer): a graph captured over a region replays
/// over the next region at the same mark, which holds new data at the same
/// offsets (the LIFO plan makes them equal); the bytes equal the eager run.
#[cfg(feature = "gk_test")]
fn cap_reused_region() -> Result<(), String> {
    with_slab_of(16 << 20, || {
        let c = Stream::fresh_for_tests();
        let (v, w) = (m::sample_e(1 << 14, 0x83), m::sample_e(1 << 14, 0x84));
        let n = 2 * v.len();
        let out = dev(DevBuf::<u64>::alloc(n, Class::Work), "out")?;
        let m0 = dev(slab::mark(), "mark")?;
        let sp = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "layer 0")?;
        let p0 = dev(sp.as_dev_on(c), "reader")?.ptr();
        let x = cap::capture(c, || cap::mix(out.ptr(), p0, n, cap::K2, c))?;
        let res = (|| -> Result<(), String> {
            sp.release(c);
            dev(slab::release_to(m0, c), "release layer 0")?;
            let sq = dev(SecretBuf::upload_on(&w, Origin::Fresh, c), "layer 1")?;
            let p1 = dev(sq.as_dev_on(c), "reader 1")?.ptr();
            ensure(p1 == p0, || "the next region is not at the same offsets".into())?;
            cap::mix(out.ptr(), p1, n, cap::K2, c)?;
            dev(c.sync(), "eager sync")?;
            let want = dev(out.download_on(c), "eager")?;
            let r = replay_twice(x, c, &[(&out, &want)]);
            sq.release(c);
            dev(slab::release_to(m0, c), "release layer 1")?;
            r
        })();
        cap::destroy(x);
        res
    })
}

/// R-12 (f), R-11: inside a capture every K2 call refuses before any CUDA
/// call, so the capture stays valid: it ends, replays twice and equals the
/// eager run; slab counters do not move; each refusal is a fault.
#[cfg(feature = "gk_test")]
fn cap_refuses() -> Result<(), String> {
    with_slab_of(16 << 20, || {
        let (c, o) = (Stream::fresh_for_tests(), Stream::fresh_for_tests());
        let v = m::sample_e(1 << 12, 0x85);
        let n = 2 * v.len();
        let m0 = dev(slab::mark(), "mark")?;
        let sc = dev(SecretBuf::upload_on(&v, Origin::Fresh, c), "on c")?;
        let so = dev(SecretBuf::upload_on(&v, Origin::Fresh, o), "on o")?;
        let src = dev(sc.as_dev_on(c), "reader c")?.ptr();
        let out = dev(DevBuf::<u64>::alloc(n, Class::Work), "out")?;
        cap::mix(out.ptr(), src, n, cap::K1, c)?;
        dev(c.sync(), "eager sync")?;
        let want = dev(out.download_on(c), "eager")?;
        let before = (slab::counts(), slab::counts2().0, slab::usage());
        let mut refused: Vec<&str> = Vec::new();
        let x = cap::capture(c, || {
            let mut no = |ok: bool, what: &'static str| {
                if !ok {
                    refused.push(what);
                }
            };
            no(SecretBuf::<u64>::alloc_on(64, c).is_err(), "alloc_on");
            no(slab::release_to(m0, c).is_err(), "release_to");
            no(SecretBuf::upload_on(&v, Origin::Fresh, c).is_err(), "upload_on");
            no(sc.download_on(c).is_err(), "download_on");
            no(so.as_dev_on(c).is_err(), "new reader");
            no(DevBuf::upload_on(&v, Class::Work, c).is_err(), "DevBuf::upload_on");
            let mut back = vec![0u8; 64];
            no(k2::d2h_bytes_on(&mut back, src as *const c_void, c).is_err(), "d2h_bytes_on");
            cap::mix(out.ptr(), src, n, cap::K1, c)
        })?;
        let after = (slab::counts(), slab::counts2().0, slab::usage());
        let r = replay_twice(x, c, &[(&out, &want)]);
        cap::destroy(x);
        let fault = slab::verdict();
        sc.release(c);
        so.release(o);
        dev(slab::release_to(m0, c), "release")?;
        r?;
        ensure(refused.is_empty(), || format!("passed inside a capture: {refused:?}"))?;
        let (c0, c1) = (before.0, after.0);
        ensure(c0.0 == c1.0 && c0.1 == c1.1 && c0.3 == c1.3 && c0.4 == c1.4, || "slab counters moved".into())?;
        ensure(before.2 == after.2, || "slab top moved inside the capture".into())?;
        ensure(after.1 - before.1 == 7, || format!("capture_refused moved by {}", after.1 - before.1))?;
        ensure(fault.is_err(), || "capture refusals are not a fault".into())
    })
}

#[cfg(not(feature = "gk_test"))]
fn cap_slab_read() -> Result<(), String> {
    Err("needs --features gk_test (capture entries)".into())
}
#[cfg(not(feature = "gk_test"))]
fn cap_fork_join() -> Result<(), String> {
    Err("needs --features gk_test (capture entries)".into())
}
#[cfg(not(feature = "gk_test"))]
fn cap_reused_region() -> Result<(), String> {
    Err("needs --features gk_test (capture entries)".into())
}
#[cfg(not(feature = "gk_test"))]
fn cap_refuses() -> Result<(), String> {
    Err("needs --features gk_test (capture entries)".into())
}

/// A buffer that outlives its region makes `release_to` refuse;
/// the residency verdict, which the prover checks before it writes the
/// proof file, is then an error. A clean run after a new setup passes.
fn refusal_fails_the_proof() -> Result<(), String> {
    slab::teardown_for_tests();
    let su = slab::setup_planned(4 << 20);
    ensure(su.is_ok(), || format!("setup {su:?}"))?;
    let clean = crate::gpu1to1::residency::verdict();
    let mut out = Ok(());
    flags::with_slab(true, || {
        out = (|| -> Result<(), String> {
            let c = Stream::compute();
            let m0 = dev(slab::mark(), "mark")?;
            let region = dev(slab::Region::open(c), "region")?;
            let leak = dev(SecretBuf::<u64>::alloc_on(1024, c), "alloc")?;
            let r = region.close();
            let v = crate::gpu1to1::residency::verdict();
            leak.release(c);
            dev(slab::release_to(m0, c), "release after the leak")?;
            ensure(r.is_err(), || "release_to below a live buffer passed".into())?;
            ensure(v.is_err(), || "a refusal left the verdict Ok: the proof would be written".into())
        })();
    });
    slab::teardown_for_tests();
    let su2 = slab::setup_planned(4 << 20);
    let again = crate::gpu1to1::residency::verdict();
    slab::teardown_for_tests();
    ensure(clean.is_ok(), || format!("verdict before any fault: {clean:?}"))?;
    out?;
    ensure(su2.is_ok() && again.is_ok(), || format!("a new setup did not clear the faults: {again:?}"))
}

/// R-12 (a): a v1 run with no v1 slab refuses before its first commit (flag
/// off, flag on with no setup, a port slab); each refusal is a fault, so
/// the verdict fails with no slab at all. A v1 setup then passes.
fn v1_no_slab_refuses() -> Result<(), String> {
    use crate::gpu1to1::residency as res;
    slab::teardown_for_tests();
    let n0 = slab::no_slab();
    let mut off = (Ok(()), Ok(()), Ok(()));
    flags::with_slab(false, || off = (res::setup_for_v1(4 << 20), res::v1_before_first_commit(), res::verdict()));
    let made_off = slab::is_setup();
    let mut on_none = Ok(());
    flags::with_slab(true, || on_none = res::v1_before_first_commit());
    let su = slab::setup_planned(4 << 20);
    let mut on_port = Ok(());
    flags::with_slab(true, || on_port = res::v1_before_first_commit());
    slab::teardown_for_tests();
    let n1 = slab::no_slab();
    let mut v1 = (Ok(()), Ok(()), Ok(()));
    flags::with_slab(true, || v1 = (res::setup_for_v1(4 << 20), res::v1_before_first_commit(), res::verdict()));
    slab::teardown_for_tests();
    ensure(off.0.is_err() && !made_off, || format!("flag off: v1 setup {:?}, slab made {made_off}", off.0))?;
    ensure(off.1.is_err(), || "flag off: the first-commit check passed".into())?;
    ensure(off.2.is_err(), || "no slab: the verdict is Ok, so a proof would be written".into())?;
    ensure(on_none.is_err(), || "flag on, no setup: the first-commit check passed".into())?;
    ensure(su.is_ok() && on_port.is_err(), || format!("port slab ({su:?}): the v1 check passed"))?;
    ensure(n1 - n0 == 4, || format!("no_slab moved by {}", n1 - n0))?;
    ensure(v1.0.is_ok() && v1.1.is_ok() && v1.2.is_ok(), || format!("v1 setup: {v1:?}"))
}

/// R-12 (b0): with the store on, H8 and H9 keep no device message (the
/// mirror has none either); openings equal the pin's registered ones.
fn registered_msg_off_device() -> Result<(), String> {
    use crate::hash_pcs::{LigeroPcs, MultilinearPcsProve as _};
    use crate::transcript::Transcript;
    let pcs = LigeroPcs::shipped();
    let open = |st: &crate::hash_pcs::LigeroProverState<B>, pt: &[E]| {
        let mut t = Transcript::new(b"e1-reg-open");
        let (v, pr) = pcs.open_ext(st, pt, &mut t);
        let (pv, cols) = pr.wire_parts();
        (v, pv.clone(), cols.clone(), t.digest())
    };
    host_store::teardown();
    host_store::setup(None);
    let r = (|| -> Result<(), String> {
        for nv in [12usize, 19] {
            let a = m::sample_b(1 << nv, 0x91 + nv as u64);
            let b2 = m::sample_b(1 << nv, 0x92 + nv as u64);
            let pt = m::sample_e(nv, 0x93 + nv as u64);
            let mut pin = None;
            flags::with(Wp::K5, true, || {
                flags::with_slab(false, || {
                    let one = pcs.commit_gpu(&a, nv, false);
                    let many = pcs.commit_many_gpu(&[&a, &b2], nv, false);
                    pin = Some((one, many));
                })
            });
            let (one, many) = pin.ok_or("no pin commit")?;
            ensure(one.0.has_gpu_msg_for_test() && many.iter().all(|s| s.0.has_gpu_msg_for_test()), || "store off: no device message".into())?;
            let want = (open(&one.0, &pt), open(&many[1].0, &pt));
            let roots = (one.1.root, many[1].1.root);
            drop((one, many));
            with_slab_of(64 << 20, || {
                let (k0, d0) = host_store::msg_dev_counts();
                let mut got = None;
                flags::with(Wp::K5, true, || {
                    let one = pcs.commit_gpu(&a, nv, false);
                    let many = pcs.commit_many_gpu(&[&a, &b2], nv, false);
                    got = Some((one, many));
                });
                let (s1, sm) = got.ok_or("no slab commit")?;
                let (k1, d1) = host_store::msg_dev_counts();
                ensure(k1 == k0 && d1 - d0 == 3, || format!("kept {} dropped {}", k1 - k0, d1 - d0))?;
                ensure(!s1.0.has_gpu_msg_for_test() && sm.iter().all(|s| !s.0.has_gpu_msg_for_test()), || "a registered state kept a device message".into())?;
                ensure(mirror::lookup(&s1.0.msg()[..]).is_none(), || "the message is in the mirror".into())?;
                ensure((s1.1.root, sm[1].1.root) == roots, || "root differs".into())?;
                let mut o = None;
                flags::with(Wp::K5, true, || o = Some((open(&s1.0, &pt), open(&sm[1].0, &pt))));
                let o = o.ok_or("no open")?;
                ensure(o.0 == want.0 && o.1 == want.1, || format!("nv={nv}: open differs from the registered arm"))
            })
            .map_err(|e| format!("nv={nv}: {e}"))?;
        }
        Ok(())
    })();
    host_store::teardown();
    println!("[K2-R12] registered messages leave the device; opens equal the registered arm");
    r
}

#[cfg(feature = "gk_test")]
static PAGE_SEEN: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "gk_test")]
fn page_probe(b: &[u8]) {
    let z = b.iter().all(|&x| x == 0);
    PAGE_SEEN.lock().unwrap_or_else(|p| p.into_inner()).push((b.len(), z));
}

/// The `PageCopy` drops since the last call, as (bytes, read back all zero).
#[cfg(feature = "gk_test")]
fn page_seen() -> Vec<(usize, bool)> {
    std::mem::take(&mut *PAGE_SEEN.lock().unwrap_or_else(|p| p.into_inner()))
}

#[cfg(feature = "gk_test")]
fn set_page_hook(f: Option<fn(&[u8])>) {
    *host_store::PAGE_HOOK.lock().unwrap_or_else(|p| p.into_inner()) = f;
}

/// Exactly `k` drops of `n` bytes since the last call, and every drop zero.
#[cfg(feature = "gk_test")]
fn page_drops(n: usize, k: usize, at: &str) -> Result<(), String> {
    let s = page_seen();
    let hits = s.iter().filter(|e| e.0 == n).count();
    ensure(hits == k, || format!("{at}: {hits} page copies of {n} B, want {k} ({s:?})"))?;
    ensure(s.iter().all(|e| e.1), || format!("{at}: a page copy was not zero before free ({s:?})"))
}

#[cfg(feature = "gk_test")]
fn panic_at_10(step: u32) {
    if step == 10 {
        panic!("planted panic after the encoding download");
    }
}

/// R-SC3 (Y2): the K5 encoding download of the block commit and of
/// `commit_many`. Store off: 1 pageable copy per call, read back zero before
/// free on Ok, on a forced error and on a panic after the copy is filled.
/// Store on: no pageable copy and pinned entries; a forced pageable copy
/// counts `page_on` and 1 mismatch in gate mode. Outputs equal the model.
#[cfg(feature = "gk_test")]
fn k5_page_copies() -> Result<(), String> {
    use crate::gpu1to1::k5::{self, CommitParts, fault};
    host_store::teardown();
    host_store::setup(None);
    set_page_hook(Some(page_probe));
    page_seen();
    let r = (|| -> Result<(), String> {
        let (rows, cols, pc) = plan::ligero_shape(16, Q, true);
        let n_enc = 2 * cols;
        let msgs: Vec<Vec<B>> = (0..2u64).map(|i| m::sample_b(rows * cols, 0xC0 + i)).collect();
        let pads: Vec<Vec<B>> = (0..2u64).map(|i| m::sample_b(rows * pc, 0xD0 + i)).collect();
        let want = (0..2)
            .map(|i| crate::gpu1to1::model::k5::commit_parts_model(&msgs[i], &pads[i], pc, rows, cols, n_enc))
            .collect::<Option<Vec<_>>>()
            .ok_or("the model refused the shape")?;
        let enc = rows * n_enc * 8;
        let refs: Vec<&[B]> = msgs.iter().map(Vec::as_slice).collect();
        let same = |p: &CommitParts, i: usize| p.levels == want[i].levels && p.encoded_col == want[i].encoded_col;
        let one = || k5::commit(&msgs[0], &pads[0], pc, rows, cols, n_enc, false);
        let many = || k5::commit_many(&refs, &pads, pc, rows, cols, n_enc);
        let m0 = k2::priv_counts().2;
        let mut out = Ok(());
        flags::with_slab(false, || {
            out = (|| -> Result<(), String> {
                let (c0, _, o0) = host_store::page_counts();
                let p = dev(one(), "block commit")?;
                ensure(same(&p, 0) && !p.encoded_col.is_pinned(), || "block commit differs from the model".into())?;
                page_drops(enc, 1, "block commit")?;
                let ps = dev(many(), "commit_many")?;
                ensure(ps.len() == 2 && same(&ps[0], 0) && same(&ps[1], 1), || "commit_many differs".into())?;
                page_drops(2 * enc, 1, "commit_many")?;
                let (c1, _, o1) = host_store::page_counts();
                ensure(c1 >= c0 + 2 && o1 == o0, || format!("page copies {c0} -> {c1}, page_on {o0} -> {o1}"))?;
                fault::set(10);
                let e = one().is_err();
                fault::set(0);
                let _ = crate::gpu1to1::k5_ffi::clear_error();
                ensure(e, || "block commit: forced error at step 10 not returned".into())?;
                page_drops(enc, 1, "block commit, forced error")?;
                fault::set(10);
                let e = many().is_err();
                fault::set(0);
                let _ = crate::gpu1to1::k5_ffi::clear_error();
                ensure(e, || "commit_many: forced error at step 10 not returned".into())?;
                page_drops(2 * enc, 1, "commit_many, forced error")?;
                fault::step_hook(Some(panic_at_10));
                let u1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(one()))).is_err();
                let u2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(many()))).is_err();
                fault::step_hook(None);
                ensure(u1 && u2, || format!("planted panics unwound: {u1} {u2}"))?;
                let s = page_seen();
                let hit = |n: usize| s.iter().filter(|e| e.0 == n).count();
                ensure(hit(enc) == 1 && hit(2 * enc) == 1, || format!("panic: page copies {s:?}"))?;
                ensure(s.iter().all(|e| e.1), || format!("panic: a page copy was not zero before free ({s:?})"))?;
                // The host answer's register step (store off) copies the message.
                fault::set(2);
                let h = k5::hook_commit(&msgs[0], &pads[0], pc, rows, cols, n_enc, true, false);
                fault::set(0);
                let h = h.ok_or("hook_commit: no host answer after a forced device error")?;
                ensure(same(&h, 0) && h.gpu_msg.is_some(), || "hook_commit host answer".into())?;
                page_drops(rows * cols * 8, 1 + usize::from(pc == cols), "register_host")?;
                drop(h);
                pin_call_passes()
            })();
        });
        out?;
        let mut on = Ok(());
        flags::with(Wp::K2, true, || {
            on = with_slab_of(1 << 20, || {
                let (_, _, o0) = host_store::page_counts();
                let (_, v0, _) = slab::counts2();
                let p = dev(one(), "store on: block commit")?;
                let (_, v1, _) = slab::counts2();
                ensure(v1 == v0 + 1, || "store on: the commit did not take the block path".into())?;
                ensure(same(&p, 0) && p.encoded_col.is_pinned(), || "store on: block commit".into())?;
                let ps = dev(many(), "store on: commit_many")?;
                let ok = ps.len() == 2 && ps.iter().all(|q| q.encoded_col.is_pinned());
                ensure(ok && same(&ps[0], 0) && same(&ps[1], 1), || "store on: commit_many".into())?;
                page_drops(enc, 0, "store on, block commit")?;
                page_drops(2 * enc, 0, "store on, commit_many")?;
                let (_, _, o1) = host_store::page_counts();
                ensure(o1 == o0, || format!("store on: page_on {o0} -> {o1}"))?;
                ensure(k2::priv_counts().2 == m0, || "store on: mismatched moved".into())?;
                drop((p, ps));
                fault::page_path(true);
                let p = dev(one(), "forced page path: commit")?;
                page_drops(enc, 1, "forced page path, block commit")?;
                let ps = dev(many(), "forced page path: commit_many")?;
                page_drops(2 * enc, 1, "forced page path, commit_many")?;
                fault::page_path(false);
                ensure(same(&p, 0) && same(&ps[0], 0) && same(&ps[1], 1), || "forced page path: outputs".into())?;
                let (_, _, o2) = host_store::page_counts();
                ensure(o2 == o1 + 2, || format!("forced page path: page_on {o1} -> {o2}, want +2"))?;
                let dm = k2::priv_counts().2 - m0;
                ensure(dm == 2 * u64::from(gate()), || format!("forced page path: mismatched +{dm}, gate {}", gate()))

            });
        });
        on?;
        println!(
            "[K2-RSC3] k5 encoding: store off 1 page copy per call, zero before free (ok, error, panic); \
             store on none; forced page copy page_on +2, mismatched +{} (gate {})",
            2 * u64::from(gate()),
            gate()
        );
        Ok(())
    })();
    fault::set(0);
    fault::step_hook(None);
    fault::page_path(false);
    set_page_hook(None);
    host_store::teardown();
    r
}

#[cfg(not(feature = "gk_test"))]
fn k5_page_copies() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// R-SC3 sweep: the K2 host copies of `Secret` bytes (`DevBuf` upload,
/// download, download_into, `SecretBuf::upload_fresh`, `check_against_host`)
/// read back zero before free, on Ok and on a forced error; `Work` makes none.
#[cfg(feature = "gk_test")]
fn k2_secret_page_copies() -> Result<(), String> {
    set_page_hook(Some(page_probe));
    page_seen();
    let v = m::sample_b(3001, 0xF3);
    let n = v.len() * std::mem::size_of::<B>();
    let up = |c: Class| DevBuf::upload(&v, c);
    let down = |b: &DevBuf<B>| b.download();
    let fresh = |seed: u64| SecretBuf::upload_fresh(&m::sample_b(3001, seed), Origin::Fresh);
    let r = (|| -> Result<(), String> {
        let m0 = k2::priv_counts().2;
        let w = dev(up(Class::Work), "work upload")?;
        ensure(dev(down(&w), "work download")? == v, || "work round trip".into())?;
        page_drops(n, 0, "Work upload and download")?;
        let s = dev(up(Class::Secret), "secret upload")?;
        page_drops(n, 1, "secret upload")?;
        ensure(dev(down(&s), "secret download")? == v, || "secret round trip".into())?;
        page_drops(n, 1, "secret download")?;
        let mut into = m::sample_b(v.len(), 0x01);
        dev(s.download_into(&mut into), "download_into")?;
        ensure(into == v, || "download_into".into())?;
        page_drops(n, 2, "secret download_into")?;
        force(2);
        let e = up(Class::Secret).is_err();
        force(0);
        ensure(e, || "forced h2d: no error".into())?;
        page_drops(n, 1, "secret upload, forced h2d error")?;
        force(3);
        let e = down(&s).is_err();
        force(0);
        ensure(e, || "forced d2h: no error".into())?;
        page_drops(n, 1, "secret download, forced d2h error")?;
        force(2);
        let e = fresh(0xF4).is_err();
        force(0);
        ensure(e, || "forced upload_fresh: no error".into())?;
        page_drops(n, 1, "upload_fresh, forced h2d error")?;
        let sb = dev(fresh(0xF5), "upload_fresh")?;
        page_drops(n, 1, "upload_fresh")?;
        if gate() {
            ensure(dev(sb.check_against_host(), "check_against_host")?, || "check_against_host".into())?;
            page_drops(n, 1, "check_against_host")?;
        }
        drop(sb);
        ensure(k2::priv_counts().2 == m0, || "mismatched moved".into())?;
        let n = (1 << 22) + 1;
        let raw = le_u64(&ek::ElemTy::B.host_bytes(n, Fill::Rand, 21));
        let g = crate::gpu_ntt::GpuMatrix::register(&raw).ok_or("pin register")?;
        let n_ext = (1 << 21) + 1;
        let ext_raw = le_u64(&ek::ElemTy::E.host_bytes(n_ext, Fill::Rand, 22));
        let ge = crate::gpu_ntt::GpuMatrix::register(&ext_raw).ok_or("pin register ext")?;
        for k in 0..3 {
            // SAFETY: a test setter of 2 statics in k2_arena.cu.
            unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail_skip(3, k) };
            let none = k2::hook_materialize(&g, n).is_none();
            force(0);
            let s = page_seen();
            let ok = none && s.len() == 1 && s[0].0 >= n * 8 && s[0].1;
            ensure(ok, || format!("materialize, d2h error at chunk {k}: fell back {none}, wipes {s:?}"))?;
            // SAFETY: as above.
            unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail_skip(3, k) };
            let none = k2::hook_materialize_ext(&ge, n_ext).is_none();
            force(0);
            let s = page_seen();
            let ok = none && s.len() == 1 && s[0].0 >= n_ext * 16 && s[0].1;
            ensure(ok, || format!("materialize_ext, d2h error at chunk {k}: fell back {none}, wipes {s:?}"))?;
        }
        let back = k2::hook_materialize(&g, n).ok_or("materialize after the errors")?;
        ensure(back.len() == n && page_seen().is_empty(), || "materialize Ok: wiped or short".into())?;
        ensure(k2::priv_counts().2 == m0, || "mismatched moved after materialize".into())?;
        pin_call_passes()?;
        println!("[K2-RSC3] k2 Secret host copies zero before free: upload, download, download_into, upload_fresh, check (gate {}); materialize(_ext) error at each chunk wipes the output", gate());
        Ok(())
    })();
    force(0);
    set_page_hook(None);
    r
}

#[cfg(not(feature = "gk_test"))]
fn k2_secret_page_copies() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k2_gk_edges() {
    run(Kind::Edge, "edge");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k2_gk_fallback() {
    run(Kind::Fallback, "fallback");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k2_census_fires() {
    run(Kind::Census, "census");
}
