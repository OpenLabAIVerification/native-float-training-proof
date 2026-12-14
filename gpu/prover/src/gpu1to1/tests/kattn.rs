#![cfg(test)]
//! K-ATTN FFI device tests (`gk_test` or `field_k3`): the FFI against D1's `build_head` and
//! `Fp8::dyadic` (other authors), and 1 row per FFI refusal. The 2 `#[test]`
//! functions are pinned (`test_census`).

#[cfg(any(feature = "gk_test", feature = "field_k3"))]
mod dev {
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    use crate::gpu1to1::core::DevErr;
    use crate::gpu1to1::kattn::{Lens, Outputs, Ptrs, Shape, refusal_name, run, tj_from_tab, ws_bytes};
    use crate::gpu1to1::kattn_ffi as ffi;
    use std::ffi::c_void;
    use ark_ff::Field;
    use zkml_reduction::cast_exact_ref::exp as d1;
    use zkml_reduction::fp8::Fp8;
    use zkml_reduction::goldilocks::Goldilocks as B;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }
    }

    /// v = code value x 2^9 by the port's `Fp8::dyadic` (another author).
    fn v512(c: u8) -> i64 {
        let f = Fp8 { sign: c & 0x80 != 0, exp: (c >> 3) & 15, mantissa: c & 7 };
        let (neg, m, k) = f.dyadic();
        let v = (m as i64) << (k + 9);
        if neg { -v } else { v }
    }

    /// A finite code with exponent in `[e0, e1]`.
    fn code(g: &mut Lcg, e0: u64, e1: u64) -> u8 {
        loop {
            let r = g.next();
            let e = e0 + (r >> 8) % (e1 - e0 + 1);
            let c = (((r & 1) << 7) | (e << 3) | ((r >> 1) & 7)) as u8;
            if c & 0x7F != 0x7F {
                return c;
            }
        }
    }

    fn fe(v: i128) -> B {
        if v >= 0 { B::from(v as u64) } else { -B::from(v.unsigned_abs() as u64) }
    }

    /// The FFI equals D1 `build_head`, `TabExp[lo]` and `sum e_D1 v` per head.
    fn one(ns: u32, heads: u32, kv: u32, seed: u64) {
        let c = d1::ExpCfg::attention(6).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("TabExp");
        let rs = d1::ExpShape::new(c, 6, tab.lb).expect("shape");
        let sh = Shape::new(ns, heads, kv, &rs, 9).expect("kattn shape");
        let (s, kd) = (1usize << ns, ffi::DHEAD);
        let mut g = Lcg(seed);
        let regime = |m: u32| [(6, 8), (4, 10), (0, 15), (0, 3), (12, 15)][(m % 5) as usize];
        let mut q = vec![0u8; heads as usize * s * kd];
        let (mut k, mut v) = (vec![0u8; kv as usize * s * kd], vec![0u8; kv as usize * s * kd]);
        for (i, x) in q.iter_mut().enumerate() {
            let (a, b) = regime((i / (s * kd)) as u32);
            *x = code(&mut g, a, b);
        }
        for (i, x) in k.iter_mut().enumerate() {
            let (a, b) = regime((i / (s * kd)) as u32 + 2);
            *x = code(&mut g, a, b);
        }
        for (i, x) in v.iter_mut().enumerate() {
            let (a, b) = regime((i / (s * kd)) as u32 + 1);
            *x = code(&mut g, a, b);
        }
        let st = Stream::compute();
        assert!(!st.is_main(), "a non-blocking stream");
        let up = |h: &[u8]| DevBuf::<u8>::upload_on(h, Class::Work, st).expect("upload");
        let (dq, dk, dv) = (up(&q), up(&k), up(&v));
        let dtab = DevBuf::<u64>::upload_on(&tab.t, Class::Work, st).expect("tab");
        let mut dtj = DevBuf::<u32>::zeroed_on(sh.tj_words(), Class::Work, st).expect("tj");
        let (nstk, nel) = sh.sizes().expect("sizes");
        let hs = heads as usize * s;
        let o = Outputs { stacks: true, av: true, smax_argf: true };
        let wsb = ws_bytes(&sh, o).expect("ws bytes");
        let mut ws = DevBuf::<u8>::zeroed_on(wsb as usize, Class::Work, st).expect("ws");
        let z64 = |n: usize| DevBuf::<u64>::zeroed_on(n, Class::Work, st).expect("buf");
        let (mut stk, mut ac, mut sm, mut den, mut avf) =
            (z64(heads as usize * nstk as usize), z64(heads as usize * nel as usize), z64(hs), z64(hs), z64(hs * kd));
        let mut pk = z64(heads as usize * nel as usize);
        let mut avi = DevBuf::<i64>::zeroed_on(hs * kd, Class::Work, st).expect("av_int");
        let mut af = DevBuf::<u32>::zeroed_on(hs, Class::Work, st).expect("argf");
        let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, st).expect("err");
        // SAFETY: every buffer has the length kattn.h names for `sh`.
        unsafe {
            tj_from_tab(&sh, dtab.ptr(), dtj.ptr_mut() as *mut u32, st.raw()).expect("tj");
            let p = Ptrs {
                q_codes: dq.ptr() as *const u8,
                k_codes: dk.ptr() as *const u8,
                v_codes: dv.ptr() as *const u8,
                tj: dtj.ptr() as *const u32,
                ws: ws.ptr_mut() as *mut c_void,
                ws_bytes: wsb,
                stacks: stk.ptr_mut(),
                acol: ac.ptr_mut(),
                packed: pk.ptr_mut(),
                smax_col: sm.ptr_mut(),
                argf: af.ptr_mut() as *mut u32,
                denoms: den.ptr_mut(),
                av_int: avi.ptr_mut() as *mut i64,
                av_field: avf.ptr_mut(),
                err: err.ptr_mut() as *mut u32,
                lens: Lens::least(&sh).expect("lens"),
            };
            run(&sh, ffi::ZERO_SLOT3, &p, st.raw()).expect("kattn run");
        }
        st.sync().expect("sync");
        assert_eq!(err.download_on(st).unwrap(), vec![0u32], "refusal word");
        let (stk, ac, sm, den) = (stk.download_on(st).unwrap(), ac.download_on(st).unwrap(), sm.download_on(st).unwrap(), den.download_on(st).unwrap());
        let (avi, avf, pk) = (avi.download_on(st).unwrap(), avf.download_on(st).unwrap(), pk.download_on(st).unwrap());
        let inv512 = B::from(512u64).inverse().expect("2^9");
        for h in 0..heads as usize {
            let gq = h / (heads / kv) as usize;
            let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let kvv: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let vv: Vec<i64> = v[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let score: Vec<i64> = (0..s * s)
                .map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kvv[(z % s) * kd + d]).sum())
                .collect();
            let hw = d1::build_head(&rs, &tab, ns as usize, &score).expect("D1 build_head");
            let mut so = h * nstk as usize;
            let mut eo = h * nel as usize;
            let mut e = vec![0u64; s * s];
            for (b, w) in hw.blocks.iter().enumerate() {
                let n = w.lo.len();
                assert_eq!(stk[so..so + 4 * n], d1::block_stack(w)[..], "head {h} block {b} stack");
                let a: Vec<u64> = w.lo.iter().map(|&l| tab.t[l as usize]).collect();
                assert_eq!(ac[eo..eo + n], a[..], "head {h} block {b} A");
                let wp: Vec<u64> = (0..n).map(|x| w.lo[x] | (w.hi[x] << rs.lb) | (w.att[x] << 63)).collect();
                assert_eq!(pk[eo..eo + n], wp[..], "head {h} block {b} packed");
                for r in 0..1usize << w.blk.nr {
                    for col in 0..1usize << w.blk.nc {
                        e[(w.blk.row_lo + r) * s + col] = w.e[w.blk.x(r, col)];
                    }
                    assert_eq!(den[h * s + w.blk.row_lo + r], w.denom[r], "head {h} row D_b");
                }
                so += 4 * n;
                eo += n;
            }
            for i in 0..s {
                let want = zkml_reduction::cast_exact_ref::to_field(hw.smax[i] as i128);
                assert_eq!(sm[h * s + i], want, "head {h} row {i} smax");
                for d in 0..kd {
                    let a9: i128 = (0..s).map(|j| e[i * s + j] as i128 * vv[j * kd + d] as i128).sum();
                    assert_eq!(avi[(h * s + i) * kd + d] as i128, a9, "head {h} av_int ({i}, {d})");
                    let f = fe(a9) * inv512;
                    assert!(avf[(h * s + i) * kd + d] < zkml_reduction::cast_exact_ref::P, "canonical av_field");
                    assert_eq!(B::from(avf[(h * s + i) * kd + d]), f, "head {h} av_field ({i}, {d})");
                }
            }
        }
        println!("KATTN_FFI_TEST ns {ns} heads {heads} kv {kv} seed {seed}: PASS (vs D1 build_head and Fp8::dyadic)");
    }

    #[cfg(any(feature = "gk_test", feature = "field_k3"))]
    #[test]
    fn kattn_ffi_equals_d1() {
        for (ns, heads, kv, seed) in [(1, 1, 1, 1), (3, 2, 1, 2), (5, 4, 2, 3), (7, 8, 2, 4), (8, 4, 1, 5)] {
            one(ns, heads, kv, seed);
        }
    }

    /// Valid buffers for 1 small call; each refusal row breaks one thing.
    #[cfg(any(feature = "gk_test", feature = "field_k3"))]
    #[test]
    fn kattn_refusals_have_names() {
        let c = d1::ExpCfg::attention(6).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("TabExp");
        let rs = d1::ExpShape::new(c, 6, tab.lb).expect("shape");
        let sh = Shape::new(3, 2, 1, &rs, 9).expect("shape");
        let (s, kd) = (8usize, ffi::DHEAD);
        let st = Stream::compute();
        let z8 = |n: usize| DevBuf::<u8>::zeroed_on(n, Class::Work, st).expect("buf");
        let z64 = |n: usize| DevBuf::<u64>::zeroed_on(n, Class::Work, st).expect("buf");
        let (dq, dk, dv) = (z8(2 * s * kd), z8(s * kd), z8(s * kd));
        let mut dtj = DevBuf::<u32>::zeroed_on(sh.tj_words(), Class::Work, st).expect("tj");
        let (nstk, _) = sh.sizes().expect("sizes");
        let o = Outputs { stacks: true, av: true, smax_argf: false };
        let wsb = ws_bytes(&sh, o).expect("ws bytes");
        let mut ws = DevBuf::<u8>::zeroed_on(wsb as usize + 16, Class::Work, st).expect("ws");
        let mut stk = z64(2 * nstk as usize);
        let mut avi = DevBuf::<i64>::zeroed_on(2 * s * kd, Class::Work, st).expect("av");
        let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, st).expect("err");
        let good = Ptrs {
            q_codes: dq.ptr() as *const u8,
            k_codes: dk.ptr() as *const u8,
            v_codes: dv.ptr() as *const u8,
            tj: dtj.ptr_mut() as *const u32,
            ws: ws.ptr_mut() as *mut c_void,
            ws_bytes: wsb,
            stacks: stk.ptr_mut(),
            av_int: avi.ptr_mut() as *mut i64,
            err: err.ptr_mut() as *mut u32,
            ..Ptrs::default()
        }
        .with_shape_lens(&sh)
        .expect("lens");
        let go = |sh: &Shape, p: &Ptrs, stream: *mut c_void| unsafe { run(sh, 0, p, stream) };
        // SAFETY: the buffers above have the `kattn.h` least lengths for `sh`.
        go(&sh, &good, st.raw()).expect("the good call runs");
        st.sync().expect("sync");
        let want = |r: Result<(), DevErr>, rc: i32| match r {
            Err(DevErr::Cuda { rc: got, at }) => {
                assert_eq!(got, rc, "refusal code");
                assert_eq!(Some(at), refusal_name(rc), "refusal name");
            }
            other => panic!("rc {rc}: got {other:?}"),
        };
        want(go(&sh, &good, std::ptr::null_mut()), ffi::RC_STREAM);
        let mut big = sh.clone();
        big.out = 21;
        want(go(&big, &good, st.raw()), ffi::RC_SHAPE);
        let mut p = good;
        p.stacks = std::ptr::null_mut();
        p.acol = p.err as *mut u64;
        want(go(&sh, &p, st.raw()), ffi::RC_SHAPE);
        let mut p = good;
        p.err = std::ptr::null_mut();
        want(go(&sh, &p, st.raw()), ffi::RC_NULL);
        let mut p = good;
        p.ws_bytes -= 1;
        want(go(&sh, &p, st.raw()), ffi::RC_WS);
        let mut p = good;
        p.ws = (p.ws as *mut u8).wrapping_add(8) as *mut c_void;
        want(go(&sh, &p, st.raw()), ffi::RC_ALIGN);
        let mut p = good;
        p.lens.stacks -= 1;
        want(go(&sh, &p, st.raw()), ffi::RC_LEN);
        let mut p = good;
        p.lens.err = 0;
        want(go(&sh, &p, st.raw()), ffi::RC_LEN);
        // ABI: the raw call with a wrong version.
        let mut a = sh.args().expect("args");
        a.abi = 1;
        // SAFETY: the ABI check comes first and reads only `a`.
        let rc = unsafe { ffi::kattn_run(&a, st.raw()) };
        assert_eq!(rc, ffi::RC_ABI, "abi");
        assert_eq!(refusal_name(rc), Some("kattn refused: RC_ABI (abi differs)"));
        st.sync().expect("sync");
        println!("KATTN_REFUSAL_TEST PASS (-10 -11 -12 -13 -14 -15 -16 each named)");
    }
}
