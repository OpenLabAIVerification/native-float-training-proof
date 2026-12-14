//! Unit and device tests for `gpu1to1::p2c_b1` (CPU layout/scalar models always run;
//! GPU twins gated on `cuda_kernels`). Credit: Deepak Buddha.

#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::ak3::{Class, DevBuf, Eng, Tab};
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::p2c_b1::*;
#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
use zkml_reduction::fasr_next::cast_exact::CommitId;
#[cfg(feature = "cuda_kernels")]
use zkml_reduction::goldilocks::Goldilocks as B;

#[test]
fn b1_ledger_scalars_check_accepts_and_refuses_by_name() {
    assert_eq!(b1_ledger_scalars_check(20, 12, 20, 17), Ok(()));
    assert_eq!(b1_ledger_scalars_check(20, 9, 20, 20), Err("mlp.h block frac below 10"));
    assert_eq!(b1_ledger_scalars_check(54, 12, 54, 51), Err("mlp.h frac F outside [10, 53]"));
    assert_eq!(b1_ledger_scalars_check(12, 14, 12, 7), Err("mlp.h frac range inverted"));
    assert_eq!(b1_ledger_scalars_check(20, 12, 21, 17), Err("skel full: B1 F and mlp.h_op disagree"));
    assert_eq!(b1_ledger_scalars_check(20, 12, 20, 18), Err("skel full: B1 F - F_lo + 9 and mlp.h_op_s disagree"));
}

#[test]
fn mont_repr_and_coalesce_and_y_pack_slots_cpu_models() {
    assert!(check_mont_repr());
    // Coalesce contiguous dst+src runs, split on dst gap or src gap.
    let got = coalesce_runs(&[
        (0, 1000, 64),
        (64, 1000 + 64 * 8, 64),
        (128, 1000 + 128 * 8, 32),
        (160, 5000, 16),          // src jump
        (200, 5000 + 16 * 8, 16), // dst jump
        (216, 5000 + 32 * 8, 0),  // empty skipped
    ]);
    assert_eq!(got, vec![(0, 1000, 160), (160, 5000, 16), (200, 5000 + 16 * 8, 16)]);

    // Mixed-size Cast Y packing matches c2p_pack exact offsets.
    let tabs = vec![
        (CommitId::Y(1), 4u32),
        (CommitId::Y(1), 4u32),
        (CommitId::Y(2), 6u32),
        (CommitId::Y(2), 6u32),
    ];
    let (used, offs) = y_pack_slots(&tabs).unwrap();
    // Two log_size=6 tabs (6 cols x 64 = 384) come first, then two log_size=4 tabs (6 cols x 16 = 96).
    assert_eq!(used, 384 + 96);
    assert_eq!(offs[2], (0, 64, 128));
    assert_eq!(offs[3], (192, 256, 320));
    assert_eq!(offs[0], (384, 400, 416));
    assert_eq!(offs[1], (432, 448, 464));

    // Exp Y packing: YLo (lb=5) and YHi (hb=7) -> YHi placed before YLo.
    let (used_e, offs_e) = y_pack_slots(&[(CommitId::YLo, 5), (CommitId::YHi, 7)]).unwrap();
    assert_eq!(used_e, 3 * 128 + 3 * 32);
    assert_eq!(offs_e[1], (0, 128, 256));
    assert_eq!(offs_e[0], (384, 416, 448));
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_b1_dev_matches_host_option_c_and_b1_layer() {
    use ark_ff::Field;
    use zkml_reduction::dyadic::Dyadic;
    use zkml_reduction::fp8::{Fp8, Fp8Grid, Fp8GridOverride};
    let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);

    let n_c = 7u32;
    let n_b = 4u32;
    let block = 1usize << n_c;
    let nb = 1usize << n_b;
    let n = 1usize << (n_c + n_b);
    let h_frac = 16u32;
    let inv_scale = B::from(1u64 << h_frac).inverse().unwrap();

    let mut rng = 0x517cc1b727220a95u64;
    let mut h_host = Vec::with_capacity(n);
    let mut w_signed = Vec::with_capacity(n);
    for b in 0..nb {
        // Span multiple block fracs in [12, 24].
        let target_f = 12u32 + (b as u32 % 13);
        let hi_m = 448u64 << target_f;
        for j in 0..block {
            let w: i64 = if j == 0 {
                if b % 2 == 0 { hi_m as i64 } else { -(hi_m as i64) }
            } else {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mag = (rng % (hi_m + 1)) as i64;
                if rng & 1 == 0 { mag } else { -mag }
            };
            w_signed.push(w);
            let wf = if w >= 0 { B::from(w as u64) } else { -B::from(w.unsigned_abs()) };
            h_host.push(wf * inv_scale);
        }
    }

    let fr = crate::resident::mlp::sound::option_c_hfracs_of(&h_host, h_frac, block);
    let f_max = fr.iter().copied().max().unwrap();
    let f_min = fr.iter().copied().min().unwrap();
    let h_s = f_max - f_min + 9;
    let inv_f_field = B::from(2u64).pow([u64::from(f_max)]).inverse().unwrap();
    let inv_f_u64 = crate::spec_gl::to_u64(inv_f_field);

    // Host reference h_op words from OCP E4M3 quantization at per-block frac.
    let mut hop_host = Vec::with_capacity(n);
    for (i, &w) in w_signed.iter().enumerate() {
        let fb_i = fr[i >> n_c];
        let (neg, mag) = (w < 0, w.unsigned_abs());
        let q = Fp8::quantize_dyadic(neg, mag, -(fb_i as i32));
        let val: B = q.to_field::<B>() * B::from(2u64).pow([u64::from(fb_i)]) * inv_f_field;
        hop_host.push(val);
    }

    let eng = Eng::new().unwrap();
    let h_u64: Vec<u64> = h_host.iter().map(|&v| crate::spec_gl::to_u64(v)).collect();
    let hop_u64: Vec<u64> = hop_host.iter().map(|&v| crate::spec_gl::to_u64(v)).collect();
    let h_dev = DevBuf::<u64>::upload_on(&h_u64, Class::Secret, eng.stream()).unwrap();
    let hop_dev = DevBuf::<u64>::upload_on(&hop_u64, Class::Secret, eng.stream()).unwrap();
    let x_view = DevView::<B>::from_raw(h_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    let hop_view = DevView::<B>::from_raw(hop_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);

    let d = b1_site_dev(&eng, &x_view, h_frac, n_c, n_b).unwrap();
    assert_eq!(d.cols.f, f_max);
    assert_eq!(d.cols.f_lo, f_min);
    b1_ledger_scalars_check(d.cols.f, d.cols.f_lo, f_max, h_s).unwrap();
    let got_fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap(), nb);
    assert_eq!(got_fb, fr, "device fb must equal host option_c_hfracs_of");
    b1_op_fracs_check(&eng, &d, &hop_view, inv_f_u64).unwrap();
    drop(d);
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_b1_dev_refuses_tampered_inputs() {
    use ark_ff::Field;
    use zkml_reduction::dyadic::Dyadic;
    use zkml_reduction::fp8::{Fp8, Fp8Grid, Fp8GridOverride};
    let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);

    let n_c = 7u32;
    let n_b = 2u32;
    let block = 1usize << n_c;
    let nb = 1usize << n_b;
    let n = 1usize << (n_c + n_b);
    let h_frac = 12u32;
    let inv_scale = B::from(1u64 << h_frac).inverse().unwrap();

    let mut h_u64 = Vec::with_capacity(n);
    let mut w_signed = Vec::with_capacity(n);
    for b in 0..nb {
        let f_t = 12u32 + b as u32;
        let hi = (448u64 << f_t) as i64;
        for j in 0..block {
            let w = if j == 0 { hi } else { (j as i64) * 1024 };
            w_signed.push(w);
            let wf = B::from(w as u64) * inv_scale;
            h_u64.push(crate::spec_gl::to_u64(wf));
        }
    }
    let f_max = 12u32 + (nb as u32 - 1);
    let inv_f_field = B::from(2u64).pow([u64::from(f_max)]).inverse().unwrap();
    let inv_f_u64 = crate::spec_gl::to_u64(inv_f_field);
    let mut hop_u64 = Vec::with_capacity(n);
    for (i, &w) in w_signed.iter().enumerate() {
        let fb_i = 12u32 + (i >> n_c) as u32;
        let q = Fp8::quantize_dyadic(false, w as u64, -(fb_i as i32));
        let val: B = q.to_field::<B>() * B::from(2u64).pow([u64::from(fb_i)]) * inv_f_field;
        hop_u64.push(crate::spec_gl::to_u64(val));
    }

    let eng = Eng::new().unwrap();
    // Control 1: non-canonical h word (>= p) refused.
    let mut h_nc = h_u64.clone();
    h_nc[5] = crate::gpu1to1::ak3::P;
    let h_nc_dev = DevBuf::<u64>::upload_on(&h_nc, Class::Secret, eng.stream()).unwrap();
    let x_nc = DevView::<B>::from_raw(h_nc_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(b1_site_dev(&eng, &x_nc, h_frac, n_c, n_b), Err(P2cB1Err::Range(e)) if e & 1 != 0));

    // Control 2: |w| >= 2^62 refused.
    let mut h_big = h_u64.clone();
    h_big[3] = crate::spec_gl::to_u64(B::from(1u64 << 62) * inv_scale);
    let h_big_dev = DevBuf::<u64>::upload_on(&h_big, Class::Secret, eng.stream()).unwrap();
    let x_big = DevView::<B>::from_raw(h_big_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(b1_site_dev(&eng, &x_big, h_frac, n_c, n_b), Err(P2cB1Err::Range(e)) if e & 2 != 0));

    // Honest build, then tamper hop.
    let h_dev = DevBuf::<u64>::upload_on(&h_u64, Class::Secret, eng.stream()).unwrap();
    let x_ok = DevView::<B>::from_raw(h_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    let d = b1_site_dev(&eng, &x_ok, h_frac, n_c, n_b).unwrap();

    // Control 3: 1 tampered h_op word refused.
    let mut hop_bad = hop_u64.clone();
    hop_bad[17] = (hop_bad[17] + 1) % crate::gpu1to1::ak3::P;
    let hop_bad_dev = DevBuf::<u64>::upload_on(&hop_bad, Class::Secret, eng.stream()).unwrap();
    let hop_bad_v = DevView::<B>::from_raw(hop_bad_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(b1_op_fracs_check(&eng, &d, &hop_bad_v, inv_f_u64), Err(P2cB1Err::Operand { mismatches, .. }) if mismatches >= 1));

    // Control 4: honest hop passes.
    let hop_dev = DevBuf::<u64>::upload_on(&hop_u64, Class::Secret, eng.stream()).unwrap();
    let hop_ok_v = DevView::<B>::from_raw(hop_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_u64).unwrap();
    drop(d);
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_b1_op_fracs_chk_refuses_wrong_block_frac() {
    use ark_ff::Field;
    use zkml_reduction::dyadic::Dyadic;
    use zkml_reduction::fp8::{Fp8, Fp8Grid, Fp8GridOverride};
    let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);

    let n_c = 7u32;
    let n_b = 2u32;
    let block = 1usize << n_c;
    let nb = 1usize << n_b;
    let n = 1usize << (n_c + n_b);
    let h_frac = 12u32;
    let inv_scale = B::from(1u64 << h_frac).inverse().unwrap();

    let mut h_u64 = Vec::with_capacity(n);
    let mut w_signed = Vec::with_capacity(n);
    for b in 0..nb {
        let f_t = 12u32 + b as u32;
        let hi = (448u64 << f_t) as i64;
        for j in 0..block {
            let w = if j == 0 { hi } else { (j as i64) * 1024 };
            w_signed.push(w);
            let wf = B::from(w as u64) * inv_scale;
            h_u64.push(crate::spec_gl::to_u64(wf));
        }
    }
    let f_max = 12u32 + (nb as u32 - 1);
    let inv_f_field = B::from(2u64).pow([u64::from(f_max)]).inverse().unwrap();
    let inv_f_u64 = crate::spec_gl::to_u64(inv_f_field);
    let build_hop = |fr: &[u32]| -> Vec<u64> {
        w_signed
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let fb_i = fr[i >> n_c];
                let q = Fp8::quantize_dyadic(false, w as u64, -(fb_i as i32));
                let val: B = q.to_field::<B>() * B::from(2u64).pow([u64::from(fb_i)]) * inv_f_field;
                crate::spec_gl::to_u64(val)
            })
            .collect()
    };
    let fr_ok: Vec<u32> = (0..nb).map(|b| 12u32 + b as u32).collect();
    let mut fr_bad = fr_ok.clone();
    fr_bad[1] = 14; // Wrong block frac in [f_lo, f]; true opf(max |w|) is 13.
    let hop_ok = build_hop(&fr_ok);
    let hop_for_bad_fb = build_hop(&fr_bad);

    let eng = Eng::new().unwrap();
    let h_dev = DevBuf::<u64>::upload_on(&h_u64, Class::Secret, eng.stream()).unwrap();
    let x_ok = DevView::<B>::from_raw(h_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    let mut d = b1_site_dev(&eng, &x_ok, h_frac, n_c, n_b).unwrap();

    // Plant wrong fb[1] on device with h_op matching fb_bad so only opf_cf catches it.
    let bad_fb_words: Vec<u64> = fr_bad
        .chunks(2)
        .map(|c| (c[0] as u64) | ((c.get(1).copied().unwrap_or(0) as u64) << 32))
        .collect();
    let saved_fb = std::mem::replace(&mut d.cols.fb, eng.upload(&bad_fb_words).unwrap());
    let hop_bad_dev = DevBuf::<u64>::upload_on(&hop_for_bad_fb, Class::Secret, eng.stream()).unwrap();
    let hop_bad_v = DevView::<B>::from_raw(hop_bad_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(
        b1_op_fracs_check(&eng, &d, &hop_bad_v, inv_f_u64),
        Err(P2cB1Err::Operand { mismatches: 1, saw_hi: 1, saw_lo: 1 })
    ));

    // Also refuse wrong fb[1] against the honest h_op words.
    let hop_ok_dev = DevBuf::<u64>::upload_on(&hop_ok, Class::Secret, eng.stream()).unwrap();
    let hop_ok_v = DevView::<B>::from_raw(hop_ok_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(
        b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_u64),
        Err(P2cB1Err::Operand { mismatches, .. }) if mismatches >= 1
    ));

    // Length mismatch on h_op is refused before launch.
    let hop_short_v = DevView::<B>::from_raw(hop_ok_dev.ptr() as usize, n - 1, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(b1_op_fracs_check(&eng, &d, &hop_short_v, inv_f_u64), Err(P2cB1Err::Refused(_))));

    // Positive control: restoring honest fb passes.
    d.cols.fb = saved_fb;
    b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_u64).unwrap();
    drop(d);
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_b1_op_fracs_chk_refuses_unattained_f_bounds() {
    use ark_ff::Field;
    use zkml_reduction::dyadic::Dyadic;
    use zkml_reduction::fp8::{Fp8, Fp8Grid, Fp8GridOverride};
    let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);

    let n_c = 7u32;
    let n_b = 2u32;
    let block = 1usize << n_c;
    let nb = 1usize << n_b;
    let n = 1usize << (n_c + n_b);
    let h_frac = 12u32;
    let inv_scale = B::from(1u64 << h_frac).inverse().unwrap();

    let mut h_u64 = Vec::with_capacity(n);
    let mut w_signed = Vec::with_capacity(n);
    for b in 0..nb {
        let f_t = 12u32 + b as u32;
        let hi = (448u64 << f_t) as i64;
        for j in 0..block {
            let w = if j == 0 { hi } else { (j as i64) * 1024 };
            w_signed.push(w);
            let wf = B::from(w as u64) * inv_scale;
            h_u64.push(crate::spec_gl::to_u64(wf));
        }
    }
    let f_max = 12u32 + (nb as u32 - 1);
    let build_hop_scaled = |f_scale: u32| -> (Vec<u64>, u64) {
        let inv_f_field = B::from(2u64).pow([u64::from(f_scale)]).inverse().unwrap();
        let inv_f_u64 = crate::spec_gl::to_u64(inv_f_field);
        let v = w_signed
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let fb_i = 12u32 + (i >> n_c) as u32;
                let q = Fp8::quantize_dyadic(false, w as u64, -(fb_i as i32));
                let val: B = q.to_field::<B>() * B::from(2u64).pow([u64::from(fb_i)]) * inv_f_field;
                crate::spec_gl::to_u64(val)
            })
            .collect();
        (v, inv_f_u64)
    };
    let (hop_ok, inv_f_ok) = build_hop_scaled(f_max);
    let (hop_hi, inv_f_hi) = build_hop_scaled(f_max + 1);

    let eng = Eng::new().unwrap();
    let h_dev = DevBuf::<u64>::upload_on(&h_u64, Class::Secret, eng.stream()).unwrap();
    let x_ok = DevView::<B>::from_raw(h_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    let mut d = b1_site_dev(&eng, &x_ok, h_frac, n_c, n_b).unwrap();

    // Control 1: F higher than any block frac (saw_hi == 0) is refused.
    d.cols.f = f_max + 1;
    let hop_hi_dev = DevBuf::<u64>::upload_on(&hop_hi, Class::Secret, eng.stream()).unwrap();
    let hop_hi_v = DevView::<B>::from_raw(hop_hi_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(
        b1_op_fracs_check(&eng, &d, &hop_hi_v, inv_f_hi),
        Err(P2cB1Err::Operand { mismatches: 0, saw_hi: 0, saw_lo: 1 })
    ));

    // Control 2: F_lo lower than any block frac (saw_lo == 0) is refused.
    d.cols.f = f_max;
    d.cols.f_lo = 11;
    let hop_ok_dev = DevBuf::<u64>::upload_on(&hop_ok, Class::Secret, eng.stream()).unwrap();
    let hop_ok_v = DevView::<B>::from_raw(hop_ok_dev.ptr() as usize, n, crate::gpu1to1::k2::Class::Secret);
    assert!(matches!(
        b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_ok),
        Err(P2cB1Err::Operand { mismatches: 0, saw_hi: 1, saw_lo: 0 })
    ));

    // Positive control: restoring honest f_lo passes.
    d.cols.f_lo = 12;
    b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_ok).unwrap();

    // Control 3: fb buffer 1 u64 word too long is refused by name.
    d.cols.fb = eng.zeroed((1usize << n_b).div_ceil(2).max(1) + 1).unwrap();
    assert!(matches!(b1_op_fracs_check(&eng, &d, &hop_ok_v, inv_f_ok), Err(P2cB1Err::Refused(_))));

    drop(d);
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_e3_deinterleave_matches_c2p_pack_and_refuses_noncanon() {
    use zkml_reduction::fasr_next::cast_exact::c2p_pack;
    let eng = Eng::new().unwrap();
    let p = crate::gpu1to1::ak3::P;
    let mk_tab = |n: usize, seed: u64| -> (Vec<[u64; 3]>, Tab) {
        let mut rng = seed;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let mut e = [0u64; 3];
            for x in &mut e {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = rng % p;
            }
            v.push(e);
        }
        let t = eng.upload_tab(&v).unwrap();
        (v, t)
    };
    let (v0, t0) = mk_tab(64, 11);
    let (v1, t1) = mk_tab(256, 22);
    let log_n = 11u32; // 2048 cells
    let tabs = [(CommitId::YLo, &t0, 6u32), (CommitId::YHi, &t1, 8u32)];
    let (cells, used) = build_y_cells_dev(&eng, &tabs, log_n).unwrap();
    assert_eq!(used, 3 * 256 + 3 * 64);
    let got = cells.download_on(eng.stream()).unwrap();

    // CPU reference via c2p_pack.
    let mut want = vec![0u64; 1 << log_n];
    let cols = [
        (CommitId::YLo, 0, 6u32),
        (CommitId::YLo, 1, 6u32),
        (CommitId::YLo, 2, 6u32),
        (CommitId::YHi, 0, 8u32),
        (CommitId::YHi, 1, 8u32),
        (CommitId::YHi, 2, 8u32),
    ];
    for s in c2p_pack(&cols) {
        let src = if s.id == CommitId::YLo { &v0 } else { &v1 };
        for (i, e) in src.iter().enumerate() {
            want[s.offset as usize + i] = e[s.slot];
        }
    }
    assert_eq!(got, want);
    drop(cells);

    // Control: non-canonical word (>= p) in Tab is refused.
    let mut bad_v = v0.clone();
    bad_v[13][2] = p;
    let bad_flat: Vec<u64> = bad_v.iter().flat_map(|e| *e).collect();
    let bad_buf = eng.upload(&bad_flat).unwrap();
    let bad_tab = Tab { buf: bad_buf, n: 64 };
    assert!(matches!(
        build_y_cells_dev(&eng, &[(CommitId::YLo, &bad_tab, 6)], log_n),
        Err(P2cB1Err::Range(e)) if e & 1 != 0
    ));
    drop((t0, t1, bad_tab));
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2cb1_mont_to_canon_matches_field_canon_and_refuses_noncanon() {
    use zkml_reduction::fasr_next::field::canon;
    assert!(check_mont_repr());
    let eng = Eng::new().unwrap();
    let p = crate::gpu1to1::ak3::P;
    let n = 1029usize;
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut vals: Vec<B> = Vec::with_capacity(n);
    vals.push(B::from(0u64));
    vals.push(B::from(1u64));
    vals.push(B::from(p - 1));
    vals.push(B::from(1u64 << 32));
    while vals.len() < n {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        vals.push(B::from(rng % p));
    }
    // SAFETY: `check_mont_repr()` asserted `B` has `u64` layout.
    let raw_mont: &[u64] = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u64, n) };
    let mut buf = eng.zeroed(n + 64).unwrap();
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
            buf.ptr_mut().add(32) as *mut c_void,
            raw_mont.as_ptr() as *const c_void,
            8 * n,
            eng.stream().raw(),
            1,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() }, 0);
    let mut err = DevBuf::<u32>::zeroed_on(1, Class::Secret, eng.stream()).unwrap();
    mont_to_canon_inplace(&eng, &mut buf, 32, n, &mut err).unwrap();
    crate::gpu1to1::p2c_b1::stream_sync(eng.stream(), "test mont").unwrap();
    assert_eq!(err.download_on(eng.stream()).unwrap()[0], 0);
    let got = buf.download_on(eng.stream()).unwrap();
    assert!(got[..32].iter().all(|&w| w == 0));
    assert!(got[32 + n..].iter().all(|&w| w == 0));
    for i in 0..n {
        assert_eq!(got[32 + i], canon(vals[i]), "mismatch at {i}");
    }

    // Control: non-canonical input word (>= p) sets error bit and clamps to 0.
    let mut bad_raw = raw_mont.to_vec();
    bad_raw[77] = p;
    let mut bad_buf = eng.upload(&bad_raw).unwrap();
    let mut err2 = DevBuf::<u32>::zeroed_on(1, Class::Secret, eng.stream()).unwrap();
    mont_to_canon_inplace(&eng, &mut bad_buf, 0, n, &mut err2).unwrap();
    crate::gpu1to1::p2c_b1::stream_sync(eng.stream(), "test mont bad").unwrap();
    assert_ne!(err2.download_on(eng.stream()).unwrap()[0] & 1, 0);
    assert_eq!(bad_buf.download_on(eng.stream()).unwrap()[77], 0);
    drop((buf, bad_buf, err, err2));
    eng.check_scrubs().unwrap();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn p2c_b1_private_refusal_text_is_fixed_with_open_control() {
    use zkml_verifier::profile::Profile;
    let private = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];
    let e_r1 = P2cB1Err::Range(1);
    let e_r2 = P2cB1Err::Range(0x1f);
    let e_o1 = P2cB1Err::Operand { mismatches: 7, saw_hi: 0, saw_lo: 1 };
    let e_o2 = P2cB1Err::Operand { mismatches: 99, saw_hi: 1, saw_lo: 0 };
    for p in private {
        let t1 = refusal_text_at(p, "b1_operand", &e_r1);
        let t2 = refusal_text_at(p, "b1_operand", &e_r2);
        let t3 = refusal_text_at(p, "b1_operand", &e_o1);
        let t4 = refusal_text_at(p, "b1_operand", &e_o2);
        assert!(t1 == t2 && t2 == t3 && t3 == t4, "private refusal must be fixed: {t1:?} vs {t4:?}");
        assert!(t1.contains(p.name()) && !t1.contains("mismatches") && !t1.contains("0x") && !t1.contains("99"), "{t1}");
        let m1 = mont_err_text_at(p, 1);
        let m2 = mont_err_text_at(p, 0x3);
        assert_eq!(m1, m2, "private mont_err text must be fixed: {m1:?} vs {m2:?}");
        assert!(m1.contains(p.name()) && !m1.contains("0x") && !m1.contains("bits"), "{m1}");
    }
    // Control: open profile distinguishes error bits and mismatch counts.
    assert_ne!(refusal_text_at(Profile::Open, "b1_operand", &e_r1), refusal_text_at(Profile::Open, "b1_operand", &e_r2));
    assert_ne!(refusal_text_at(Profile::Open, "b1_operand", &e_o1), refusal_text_at(Profile::Open, "b1_operand", &e_o2));
    assert_ne!(mont_err_text_at(Profile::Open, 1), mont_err_text_at(Profile::Open, 0x3));
}

// B1 (review_w5_mempool_2f44c507): the stream-0 to compute-stream order of the p2c_b1 device readers. A slow
// stream-0 producer (`witdev_tests::stream0`) is the only writer of the resident tensor; the reader runs on the
// non-blocking compute stream of `Eng`. Guard: `eng.stream().wait_main()` at b1_site_dev and b1_op_fracs_check.
#[cfg(feature = "cuda_kernels")]
mod stream0_order {
    use super::*;
    use crate::gpu1to1::witdev_tests::stream0::SlowBlock;
    use ark_ff::Field;
    use zkml_reduction::dyadic::Dyadic;
    use zkml_reduction::fp8::{Fp8, Fp8Grid, Fp8GridOverride};

    const N_C: u32 = 7;
    const N_B: u32 = 2;
    const H_FRAC: u32 = 12;

    fn view(b: &SlowBlock) -> DevView<B> {
        DevView::<B>::from_raw(b.ptr() as usize, b.n, crate::gpu1to1::k2::Class::Secret)
    }

    /// (h words, signed w, h_op words, 2^-F as u64) of 4 blocks of 128 cells at block fracs 12..15.
    fn fixture() -> (Vec<u64>, Vec<i64>, Vec<u64>, u64) {
        let (block, nb) = (1usize << N_C, 1usize << N_B);
        let inv_scale = B::from(1u64 << H_FRAC).inverse().unwrap();
        let (mut h, mut w_signed) = (Vec::new(), Vec::new());
        for b in 0..nb {
            let hi = (448u64 << (12 + b as u32)) as i64;
            for j in 0..block {
                let w = if j == 0 { hi } else { (j as i64) * 1024 };
                w_signed.push(w);
                h.push(crate::spec_gl::to_u64(B::from(w as u64) * inv_scale));
            }
        }
        let f_max = 12u32 + (nb as u32 - 1);
        let inv_f = B::from(2u64).pow([u64::from(f_max)]).inverse().unwrap();
        let hop: Vec<u64> = w_signed
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let fb = 12u32 + (i >> N_C) as u32;
                let q = Fp8::quantize_dyadic(false, w as u64, -(fb as i32));
                crate::spec_gl::to_u64(q.to_field::<B>() * B::from(2u64).pow([u64::from(fb)]) * inv_f)
            })
            .collect();
        (h, w_signed, hop, crate::spec_gl::to_u64(inv_f))
    }

    /// b1_site_dev: the cells of a slow stream-0 `mlp.h` are the signed lift.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn b1_site_dev_orders_after_a_slow_stream0_producer() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);
        let eng = Eng::new().unwrap();
        let (h, w, _hop, _inv) = fixture();
        let warm = DevBuf::<u64>::upload_on(&h, Class::Secret, eng.stream()).unwrap();
        let wv = DevView::<B>::from_raw(warm.ptr() as usize, h.len(), crate::gpu1to1::k2::Class::Secret);
        drop(b1_site_dev(&eng, &wv, H_FRAC, N_C, N_B).unwrap());
        for t in 0..3 {
            let p = SlowBlock::launch(&h);
            let d = b1_site_dev(&eng, &view(&p), H_FRAC, N_C, N_B).unwrap_or_else(|e| panic!("trial {t}: {e:?}"));
            let c = d.cells.download_on(eng.stream()).unwrap();
            for i in 0..h.len() {
                assert_eq!(c[i] as i64, w[i], "trial {t}: cell {i}: the b1_site_dev read ran before the stream-0 producer");
            }
        }
    }

    /// b1_op_fracs_check: a slow stream-0 `mlp.h_op` equal to the port value is accepted.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn b1_op_fracs_check_orders_after_a_slow_stream0_producer() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let _fp8_grid = Fp8GridOverride::set(Fp8Grid::Ocp448);
        let eng = Eng::new().unwrap();
        let (h, _w, hop, inv_f) = fixture();
        let h_dev = DevBuf::<u64>::upload_on(&h, Class::Secret, eng.stream()).unwrap();
        let hv = DevView::<B>::from_raw(h_dev.ptr() as usize, h.len(), crate::gpu1to1::k2::Class::Secret);
        let d = b1_site_dev(&eng, &hv, H_FRAC, N_C, N_B).unwrap();
        b1_op_fracs_check(&eng, &d, &view(&SlowBlock::launch(&hop)), inv_f).expect("warm run");
        for t in 0..3 {
            let p = SlowBlock::launch(&hop);
            let r = b1_op_fracs_check(&eng, &d, &view(&p), inv_f);
            assert!(r.is_ok(), "trial {t}: {r:?}: the b1_op_fracs_check read ran before the stream-0 producer");
        }
    }
}
