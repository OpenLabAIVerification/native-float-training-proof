#![cfg(test)]
//! A2B: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case: device == model == pin `build_witness`, element by element.

use crate::bf16::Bf16;
use crate::committed_cast_lean::{build_witness, LeanParams};
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::gpu1to1::a2b::witness::{self, Fault, FAULT};
use crate::gpu1to1::core::{DevErr, B};
use crate::gpu1to1::model::a2b::{self as m, tests as g};
use crate::spec_gl::{from_u64, to_u64};

/// (alphabet, frac): every fp8 row, plus the bf16 frac axis.
/// `true` = bf16.
const CASES: &[(bool, u32)] = &[
    (true, 0),
    (true, 13),
    (true, 14),
    (true, 20),
    (true, 21),
    (true, 22),
    (true, 40),
    (true, 53),
    (true, 62),
    (false, 27),
    (false, 37),
    (false, 38),
    (false, 39),
    (false, 40),
    (false, 41),
    (false, 42),
    (false, 43),
    (false, 53),
];

/// Shape axis; 14-16 cross `WIT_CHUNK`. 18 and 20 run on 3 params.
const NVARS: &[u32] = &[1, 2, 5, 14, 15, 16];
const BIG: &[(bool, u32, u32)] = &[(true, 21, 18), (false, 37, 20), (false, 53, 18)];

fn params(bf16: bool, f: u32) -> LeanParams {
    if bf16 { g::bf(f) } else { g::f8(f) }
}

fn census(site: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
}

/// device == model == pin. Returns `Some(#exceptions)` when the pin accepts.
fn check3<T: Dyadic>(p: &LeanParams, wide: &[B], out: &[T]) -> Option<usize> {
    let pin = build_witness(wide, out, p);
    let dev = witness::run(wide, out, p);
    let model = m::codes_of(out).and_then(|codes| {
        let w: Vec<u64> = wide.iter().map(|&x| to_u64(x)).collect();
        m::witness_model(&w, &codes, &m::code_table::<T>(p).unwrap(), &m::cast_desc(p).unwrap())
    });
    match pin {
        None => {
            assert!(model.is_none(), "{p:?}: pin refused, model accepted");
            match dev {
                Err(DevErr::Shape(_)) => {}
                other => panic!("{p:?}: pin refused, device gave {:?}", other.map(|w| w.cols.len())),
            }
            None
        }
        Some(pw) => {
            let (mc, me) = model.unwrap_or_else(|| panic!("{p:?}: pin accepted, model refused"));
            let dw = dev.unwrap_or_else(|e| panic!("{p:?}: pin accepted, device {e:?}"));
            assert_eq!(dw.cols.len(), pw.cols.len(), "{p:?}");
            for c in 0..pw.cols.len() {
                for i in 0..wide.len() {
                    let (x, y, z) = (to_u64(pw.cols[c][i]), mc[c][i], to_u64(dw.cols[c][i]));
                    assert!(x == y && y == z, "{p:?} col {c} elem {i}: pin {x} model {y} dev {z}");
                }
            }
            assert_eq!(pw.exceptions, me, "{p:?} model exceptions");
            assert_eq!(pw.exceptions, dw.exceptions, "{p:?} device exceptions");
            forget_all(&dw.cols);
            Some(pw.exceptions.len())
        }
    }
}

fn family<T: Dyadic>(p: &LeanParams, nvs: &[u32], seed: u64) -> usize {
    let fp8 = p.alphabet == crate::committed_cast_lean::Alphabet::Fp8;
    let mut r = g::Rng(seed | 1);
    let c = 1usize << 14;
    let mut cases = 0;
    for &nv in nvs {
        let n = 1usize << nv;
        let cs = g::make_case::<T>(&mut r, p, n, &[], false);
        assert_eq!(check3(p, &cs.wide, &g::targets::<T>(&cs.codes_t)), Some(0), "{p:?} n {n}");
        cases += 1;
        if !fp8 {
            let mut cs = g::make_case::<T>(&mut r, p, n, &[], false);
            let last = cs.wide.len() - 1;
            cs.wide[last] = from_u64(g::field_of((1i128 << 62) + (r.next() % (1 << 40)) as i128, p.frac_bits));
            assert_eq!(check3(p, &cs.wide, &g::targets::<T>(&cs.codes_t)), None, "{p:?} refusal");
            cases += 1;
            continue;
        }
        let plant: Vec<usize> = if n > 3 * c + 9 {
            vec![3, 7, c + 1, c + 2, 3 * c + 9]
        } else if n > 7 {
            vec![0, 3, 7, n - 1]
        } else {
            vec![0]
        };
        let cs = g::make_case::<T>(&mut r, p, n, &plant, false);
        assert_eq!(check3(p, &cs.wide, &g::targets::<T>(&cs.codes_t)), Some(plant.len()), "{p:?} plant");
        let k = n.min(1 << 12);
        let cs = g::make_case::<T>(&mut r, p, k, &[], true);
        assert_eq!(check3(p, &cs.wide, &g::targets::<T>(&cs.codes_t)), Some(k), "{p:?} all saturating");
        let mut cs = g::make_case::<T>(&mut r, p, n, &plant, false);
        let last = cs.wide.len() - 1;
        cs.wide[last] = from_u64(g::field_of((1i128 << 62) + (r.next() % (1 << 40)) as i128, p.frac_bits));
        assert_eq!(check3(p, &cs.wide, &g::targets::<T>(&cs.codes_t)), None, "{p:?} refusal");
        cases += 3;
    }
    cases
}

#[cfg(feature = "gk_test")]
fn embed_edges() -> usize {
    let vs: Vec<i128> = [0i128, 1, (1 << 63), (1 << 64) - 1, 1 << 64, (1 << 64) + 1, 1 << 100, m::GL_P as i128]
        .iter()
        .flat_map(|&v| [v, -v])
        .collect();
    embed_dev(&vs)
}

/// `embed_i128` through `a2b_put3` (columns v, -v, v) == the pin.
#[cfg(feature = "gk_test")]
fn embed_dev(vs: &[i128]) -> usize {
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    let words: Vec<u64> = vs.iter().flat_map(|&v| m::i128_words(v)).collect();
    let n = vs.len();
    let inp = DevBuf::upload(&words, Class::Work).unwrap();
    let mut cols: Vec<DevBuf<B>> = (0..3).map(|_| DevBuf::alloc(n, Class::Work).unwrap()).collect();
    let ptrs: Vec<u64> = cols.iter_mut().map(|c| c.ptr_mut() as u64).collect();
    let ptrs_d = DevBuf::upload(&ptrs, Class::Work).unwrap();
    // SAFETY: `inp` holds 2n words, `ptrs_d` 3 pointers to n-element columns.
    let rc = unsafe {
        crate::gpu1to1::a2b_ffi::zkml_1to1_a2b_test_put3(
            inp.ptr(),
            n,
            ptrs_d.ptr() as *const *mut u64,
            Stream::main().raw(),
        )
    };
    assert_eq!(rc, 0);
    let got: Vec<Vec<B>> = cols.iter().map(|c| c.download().unwrap()).collect();
    for (i, &v) in vs.iter().enumerate() {
        for (c, x) in [v, -v, v].into_iter().enumerate() {
            let pin = crate::committed_cast_lean::embed_i128(x);
            assert_eq!(got[c][i], pin, "embed col {c} v {x}");
            assert_eq!(to_u64(pin), m::embed_model(x));
        }
    }
    n
}

/// Device == model == pin, for the driver in `model::a2b::tests`.
struct DevChk;
impl g::Chk for DevChk {
    fn run<T: Dyadic>(&mut self, p: &LeanParams, wide: &[B], out: &[T]) -> Option<usize> {
        check3(p, wide, out)
    }
    fn refused<T: Dyadic>(&mut self, p: &LeanParams, wide: &[B], out: &[T]) {
        assert!(matches!(witness::run(wide, out, p), Err(DevErr::Shape(_))), "{p:?}: twin must refuse");
        assert!(crate::gpu1to1::a2b::hook_witness(wide, out, p).is_none(), "{p:?}: hook must give the pin body");
    }
    fn zc<T: Dyadic>(&mut self, p: &LeanParams, n: usize, plant: &[usize], seed: u64) -> bool {
        zc_l15::<T>(p, n, plant, seed)
    }
    fn embed(&mut self, vs: &[i128]) -> usize {
        #[cfg(feature = "gk_test")]
        return embed_dev(vs);
        #[cfg(not(feature = "gk_test"))]
        {
            eprintln!("[A2B-GK-DEV] l15 embed edges ({}) need --features gk_test: not run", vs.len());
            0
        }
    }
}

/// Zero-check: the H23 body == `prove3_ext_stacked` on a pin witness,
/// `tau` with a 0 and a 1 coordinate. `false`: the twin refused (Shape).
fn zc_l15<T: Dyadic>(p: &LeanParams, n: usize, plant: &[usize], seed: u64) -> bool {
    use crate::committed_cast_lean::{layout, zc_rows};
    use crate::gpu1to1::a2b::zc;
    use crate::gpu1to1::core::E;
    use crate::transcript::Transcript;
    let mut r = g::Rng(seed | 1);
    let cs = g::make_case::<T>(&mut r, p, n, plant, false);
    let out = g::targets::<T>(&cs.codes_t);
    let wit = build_witness(&cs.wide, &out, p).expect("honest witness");
    assert_eq!(wit.exceptions, plant, "{p:?} n {n}");
    let nv = n.trailing_zeros();
    let mut tau: Vec<E> = (0..nv).map(|_| rand_e(&mut r)).collect();
    if nv >= 2 {
        tau[0] = E::from(0u64);
        tau[1] = E::from(1u64);
    }
    let lay = layout(p);
    let mut t1 = Transcript::new(b"a2b-gk-l15");
    let pin = crate::sumcheck_ext::prove3_ext_stacked(n, [true; 2], &zc_rows(&wit, &lay, p, n, &tau), &mut t1);
    let mut t2 = Transcript::new(b"a2b-gk-l15");
    let d0 = t2.digest();
    let got = zc::run(&wit, p, n, &tau, &mut t2);
    forget_all(&wit.cols);
    match got {
        Ok(d) => {
            assert_eq!((d.0, &d.2, d.3, d.4, d.5), (pin.0, &pin.2, pin.3, pin.4, pin.5), "{p:?} n {n}");
            assert_eq!(d.1.round_polys, pin.1.round_polys, "{p:?} n {n}");
            assert_eq!(t2.digest(), t1.digest(), "{p:?} n {n} digest");
            true
        }
        Err(DevErr::Shape(e)) => {
            assert_eq!(t2.digest(), d0, "{p:?}: a refusal wrote the transcript");
            eprintln!("[A2B-L15] zero-check host body (twin refuses: {e}) {p:?} n {n}");
            false
        }
        Err(e) => panic!("{p:?} n {n}: zero-check {e:?}"),
    }
}

fn rand_e(r: &mut g::Rng) -> crate::gpu1to1::core::E {
    crate::gpu1to1::core::E::new(from_u64(r.next() % m::GL_P), from_u64(r.next() % m::GL_P))
}

/// The round-0 message and folds of the cast row source on the
/// device == `stacked_round0` over the pin `zc_rows`, on a twin transcript.
fn zc0_case<T: Dyadic>(p: &LeanParams, nv: u32, plant: &[usize], seed: u64) {
    use crate::committed_cast_lean::{eq_weights_ext, layout, zc_rows};
    use crate::gpu1to1::a2b::zc;
    use crate::gpu1to1::core::E;
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    use crate::transcript::Transcript;
    let mut r = g::Rng(seed | 1);
    let n = 1usize << nv;
    let cs = g::make_case::<T>(&mut r, p, n, plant, false);
    let out = g::targets::<T>(&cs.codes_t);
    let wit = build_witness(&cs.wide, &out, p).expect("honest witness");
    assert_eq!(wit.exceptions.len(), plant.len(), "{p:?}");
    let mut tau: Vec<E> = (0..nv).map(|_| rand_e(&mut r)).collect();
    if nv >= 2 {
        tau[0] = E::from(0u64);
        tau[1] = E::from(1u64);
    }
    let lay = layout(p);
    let at = zc_rows(&wit, &lay, p, n, &tau);
    let mut t1 = Transcript::new(b"a2b-gk-zc0");
    let (rp, r0, folds) = crate::sumcheck_ext::stacked_round0(n, [true; 2], &at, &mut t1);

    let eq = DevBuf::upload(&eq_weights_ext(&tau), Class::Work).unwrap().view();
    let z = zc::build(&wit, p, n, eq).unwrap();
    assert_eq!(z.mask.is_some(), !plant.is_empty());
    let mut msg = DevBuf::<u64>::alloc(8, Class::Work).unwrap();
    let ctx = &z.ctx as *const zc::CastAtC as *const std::ffi::c_void;
    // SAFETY: `ctx` holds live device views of n elements; `msg` is 8 words.
    let rc = unsafe {
        crate::gpu1to1::a2b_ffi::zkml_1to1_a2b_zc0_msg(ctx, n, 3, std::ptr::null_mut(), msg.ptr_mut(), Stream::main().raw())
    };
    assert_eq!(rc, 0);
    let mw = msg.download().unwrap();
    let rp_dev: [E; 4] = std::array::from_fn(|x| E::new(from_u64(mw[2 * x]), from_u64(mw[2 * x + 1])));
    assert_eq!(rp_dev, rp, "{p:?} n {n} round-0 message");
    let mut t2 = Transcript::new(b"a2b-gk-zc0");
    zkml_reduction::sumcheck_form_b::absorb_round4(&mut t2, &rp_dev);
    assert_eq!(crate::goldilocks::challenge_goldilocks2(&mut t2), r0);
    let half = n / 2;
    let mut fo = DevBuf::<E>::alloc(3 * 2 * half, Class::Work).unwrap();
    // SAFETY: `fo` holds 3 x 2 x n/2 E.
    let rc = unsafe {
        crate::gpu1to1::a2b_ffi::zkml_1to1_a2b_zc0_fold(
            ctx,
            n,
            3,
            [to_u64(r0.c0), to_u64(r0.c1)].as_ptr(),
            fo.ptr_mut(),
            Stream::main().raw(),
        )
    };
    assert_eq!(rc, 0);
    let got = fo.download().unwrap();
    for x in 0..3 {
        assert_eq!(&got[x * 2 * half..(x + 1) * 2 * half], &folds[x][..], "{p:?} n {n} fold col {x}");
    }
    drop(z);
    forget_all(&wit.cols);
}

/// The H23 body == `prove3_ext_stacked` (6-tuple and digest). `false` when
/// K3 returns `Unimplemented` (the body then fell back before any `fs`).
fn zc_hook_case<T: Dyadic>(p: &LeanParams, nv: u32, plant: &[usize], seed: u64) -> bool {
    use crate::committed_cast_lean::{layout, zc_rows};
    use crate::gpu1to1::a2b::zc;
    use crate::gpu1to1::core::E;
    use crate::transcript::Transcript;
    let mut r = g::Rng(seed | 1);
    let n = 1usize << nv;
    let cs = g::make_case::<T>(&mut r, p, n, plant, false);
    let out = g::targets::<T>(&cs.codes_t);
    let wit = build_witness(&cs.wide, &out, p).expect("honest witness");
    let tau: Vec<E> = (0..nv).map(|_| rand_e(&mut r)).collect();
    let lay = layout(p);
    let mut t1 = Transcript::new(b"a2b-gk-zc");
    t1.absorb_bytes(b"prefix");
    let pin = crate::sumcheck_ext::prove3_ext_stacked(n, [true; 2], &zc_rows(&wit, &lay, p, n, &tau), &mut t1);
    let mut t2 = Transcript::new(b"a2b-gk-zc");
    t2.absorb_bytes(b"prefix");
    let d0 = t2.digest();
    let got = zc::run(&wit, p, n, &tau, &mut t2);
    forget_all(&wit.cols);
    match got {
        Ok(d) => {
            assert_eq!((d.0, &d.2, d.3, d.4, d.5), (pin.0, &pin.2, pin.3, pin.4, pin.5), "{p:?} n {n}");
            assert_eq!(d.1.round_polys, pin.1.round_polys, "{p:?} n {n}");
            assert_eq!(t2.digest(), t1.digest(), "{p:?} n {n} digest");
            true
        }
        Err(DevErr::Unimplemented(_)) => {
            assert_eq!(t2.digest(), d0, "{p:?}: a stub fallback wrote the transcript");
            false
        }
        Err(e) => panic!("{p:?} n {n}: zero-check {e:?}"),
    }
}

/// Faults: a msg-kernel fault (before `fs`) is `Err` with the digest
/// unchanged; a fold-kernel fault (after `fs`) still gives the pin tuple.
fn zc_fault_case(p: &LeanParams, fault: crate::gpu1to1::a2b::zc::ZcFault) -> bool {
    use crate::committed_cast_lean::{layout, zc_rows};
    use crate::gpu1to1::a2b::zc::{self, ZcFault, ZC_FAULT};
    use crate::gpu1to1::core::E;
    use crate::transcript::Transcript;
    let mut r = g::Rng(0x2F + p.frac_bits as u64);
    let nv = 12u32;
    let n = 1usize << nv;
    let cs = g::make_case::<Fp8>(&mut r, p, n, &[2], false);
    let out = g::targets::<Fp8>(&cs.codes_t);
    let wit = build_witness(&cs.wide, &out, p).expect("honest witness");
    let tau: Vec<E> = (0..nv).map(|_| rand_e(&mut r)).collect();
    let lay = layout(p);
    let mut t1 = Transcript::new(b"a2b-gk-zcf");
    let pin = crate::sumcheck_ext::prove3_ext_stacked(n, [true; 2], &zc_rows(&wit, &lay, p, n, &tau), &mut t1);
    let mut t2 = Transcript::new(b"a2b-gk-zcf");
    let d0 = t2.digest();
    ZC_FAULT.with(|x| x.set(fault));
    let got = zc::run(&wit, p, n, &tau, &mut t2);
    ZC_FAULT.with(|x| x.set(ZcFault::None));
    forget_all(&wit.cols);
    match (fault, got) {
        (_, Err(DevErr::Unimplemented(_))) => {
            assert_eq!(t2.digest(), d0);
            false
        }
        (ZcFault::Msg, Err(_)) => {
            assert_eq!(t2.digest(), d0, "{p:?}: msg fault wrote the transcript");
            true
        }
        (ZcFault::Fold, Ok(d)) => {
            assert_eq!((d.0, &d.2, d.3, d.4, d.5), (pin.0, &pin.2, pin.3, pin.4, pin.5), "{p:?} fold fault");
            assert_eq!(d.1.round_polys, pin.1.round_polys);
            assert_eq!(t2.digest(), t1.digest());
            true
        }
        (f, g) => panic!("{p:?} {f:?}: unexpected {:?}", g.map(|x| x.0)),
    }
}

fn zc_hook_cases() -> (usize, usize) {
    let (mut ok, mut stub) = (0, 0);
    for f in [37u32, 41] {
        for fault in [crate::gpu1to1::a2b::zc::ZcFault::Msg, crate::gpu1to1::a2b::zc::ZcFault::Fold] {
            if zc_fault_case(&g::f8(f), fault) { ok += 1 } else { stub += 1 }
        }
    }
    let mut tally = |b: bool| if b { ok += 1 } else { stub += 1 };
    for nv in [1u32, 2, 14, 18] {
        tally(zc_hook_case::<Bf16>(&g::bf(21), nv, &[], 0x6C0 + nv as u64));
        for f in [37u32, 41] {
            tally(zc_hook_case::<Fp8>(&g::f8(f), nv, &[], 0x7C0 + (f + nv) as u64));
            tally(zc_hook_case::<Fp8>(&g::f8(f), nv, &[0], 0x8C0 + (f + nv) as u64));
        }
    }
    (ok, stub)
}

fn zc0_cases() -> usize {
    let mut k = 0;
    for nv in [1u32, 2, 14, 18] {
        zc0_case::<Bf16>(&g::bf(21), nv, &[], 0x2C0 + nv as u64);
        zc0_case::<Bf16>(&g::bf(62), nv, &[], 0x3C0 + nv as u64);
        for f in [37u32, 41, 53] {
            zc0_case::<Fp8>(&g::f8(f), nv, &[], 0x4C0 + (f + nv) as u64);
            let plant: Vec<usize> = if nv >= 14 { vec![0, 5, (1 << nv) - 1] } else { vec![1] };
            zc0_case::<Fp8>(&g::f8(f), nv, &plant, 0x5C0 + (f + nv) as u64);
            k += 2;
        }
        k += 2;
    }
    k
}

/// Drops the mirror entries of `cols` (a no-op with K2 off), so a later case
/// at a reused address cannot hit a stale entry.
fn forget_all(cols: &[Vec<B>]) {
    for c in cols {
        crate::gpu1to1::mirror::forget(c);
    }
}

/// The device bytes of `v` equal the packed host slice.
fn same_dev(v: &crate::gpu1to1::mirror::DevView<B>, h: &[B]) -> bool {
    use crate::gpu1to1::core::DevElem;
    let mut want = vec![0u8; h.len() * 8];
    B::pack(h, &mut want);
    let mut got = vec![0u8; want.len()];
    let r = crate::gpu1to1::k2::d2h_bytes(&mut got, v.ptr() as *const std::ffi::c_void, "a2b gk mirror");
    r.is_ok() && got == want
}

/// The code-table cache keys on the target type: bf16 and fp16 share 16-bit
/// codes, so a key without the type would give fp16 the bf16 table.
fn table_key_case() -> usize {
    use crate::fp16::Fp16;
    use crate::gpu1to1::a2b::codes;
    let p = g::bf(21);
    let bf = codes::table_for::<Bf16>(&p).expect("bf16 table");
    let fp = codes::table_for::<Fp16>(&p).expect("fp16 table");
    let (bf_pin, fp_pin) = (m::code_table::<Bf16>(&p).unwrap(), m::code_table::<Fp16>(&p).unwrap());
    assert!(bf_pin != fp_pin, "the case must tell the 2 types apart");
    assert!(*bf == bf_pin, "bf16 cached table");
    assert!(*fp == fp_pin, "fp16 got the cached table of another type");
    2
}

/// K2 on: H22 publishes the columns (device bytes = host) and never `wide`;
/// H23 reads them, equals the pin, and forgets every one.
fn mirror_case<T: Dyadic>(p: &LeanParams, nv: u32, plant: &[usize], seed: u64) {
    use crate::committed_cast_lean::{layout, zc_rows};
    use crate::gpu1to1::core::E;
    use crate::gpu1to1::{flags, mirror};
    use crate::transcript::Transcript;
    let mut r = g::Rng(seed | 1);
    let n = 1usize << nv;
    let cs = g::make_case::<T>(&mut r, p, n, plant, false);
    let out = g::targets::<T>(&cs.codes_t);
    let pin = build_witness(&cs.wide, &out, p).expect("honest witness");
    let tau: Vec<E> = (0..nv).map(|_| rand_e(&mut r)).collect();
    let mut t1 = Transcript::new(b"a2b-gk-mirror");
    let pz = crate::sumcheck_ext::prove3_ext_stacked(n, [true; 2], &zc_rows(&pin, &layout(p), p, n, &tau), &mut t1);
    flags::with(flags::Wp::K2, true, || {
        let held = mirror::bytes_held();
        let w = crate::gpu1to1::a2b::hook_witness(&cs.wide, &out, p).flatten().expect("twin witness");
        assert!(w.cols == pin.cols && w.exceptions == pin.exceptions, "{p:?}: twin witness");
        assert!(!mirror::peek(&cs.wide), "{p:?}: wide is in the mirror");
        for (c, h) in w.cols.iter().enumerate() {
            let v = mirror::lookup(h).unwrap_or_else(|| panic!("{p:?}: col {c} not published"));
            assert!(same_dev(&v, h), "{p:?}: col {c} mirror bytes");
        }
        assert_eq!(mirror::bytes_held(), held + w.cols.len() * n * 8, "{p:?}: published bytes");
        let mut t2 = Transcript::new(b"a2b-gk-mirror");
        let d = crate::gpu1to1::a2b::hook_zerocheck(&w, p, n, &tau, &mut t2).expect("twin zero-check");
        assert_eq!((d.0, &d.2, d.3, d.4, d.5), (pz.0, &pz.2, pz.3, pz.4, pz.5), "{p:?} n {n}");
        assert_eq!(d.1.round_polys, pz.1.round_polys, "{p:?} n {n}");
        assert_eq!(t2.digest(), t1.digest(), "{p:?} n {n} digest");
        for (c, h) in w.cols.iter().enumerate() {
            assert!(!mirror::peek(h), "{p:?}: col {c} kept after H23");
        }
        assert_eq!(mirror::bytes_held(), held, "{p:?}: mirror bytes after H23");
    });
}

fn mirror_cases() -> usize {
    mirror_case::<Bf16>(&g::bf(21), 1, &[], 0x9C1);
    mirror_case::<Bf16>(&g::bf(21), 14, &[], 0x9C2);
    mirror_case::<Fp8>(&g::f8(37), 12, &[0, 5], 0x9C3);
    mirror_case::<Fp8>(&g::f8(41), 15, &[3], 0x9C4);
    4
}

fn one<T: Dyadic>(p: &LeanParams, ws: &[i128], t: T) -> Option<usize> {
    let wide: Vec<B> = ws.iter().map(|&w| from_u64(g::field_of(w, p.frac_bits))).collect();
    check3(p, &wide, &vec![t; ws.len()])
}

/// The value edges, on the device (same set as the model edges test).
fn value_edges() -> usize {
    let mut k = 0;
    // bf16 ties u = 0 and v = 0; one past each refuses.
    let p = g::bf(21);
    let t = Bf16 { sign: false, exp: 140, mantissa: 3 };
    let (a, hb) = crate::committed_cast_lean::pair_of(t, &p).unwrap();
    assert_eq!(one(&p, &[a + hb, a - hb, a, a + hb], t), Some(0));
    assert_eq!(one(&p, &[a, a + hb + 1], t), None);
    assert_eq!(one(&p, &[a - hb - 1, a], t), None);
    // fp8 f 27: |w| = 2^(w_bits-1) - 1 saturates on +-max; 2^(w_bits-1) refuses.
    let p = g::f8(27);
    let lim = (1i128 << (p.w_bits() - 1)) - 1;
    let mx = Fp8 { sign: false, exp: 15, mantissa: 7 };
    assert_eq!(one(&p, &[lim, p.t(), lim, p.t()], mx), Some(4));
    assert_eq!(one(&p, &[-lim, -p.t()], Fp8 { sign: true, ..mx }), Some(2));
    assert_eq!(one(&p, &[lim + 1], mx), None);
    assert_eq!(one(&p, &[-p.t()], mx), None);
    assert_eq!(one(&p, &[p.t()], Fp8 { sign: false, exp: 15, mantissa: 6 }), None);
    // w = 0 on zero, both regimes and alphabets; the bf16 zero window.
    assert_eq!(one(&g::f8(27), &[0, 0], Fp8::ZERO), Some(0));
    assert_eq!(one(&g::f8(41), &[0, 0], Fp8::ZERO), Some(0));
    let z = Bf16 { sign: false, exp: 0, mantissa: 0 };
    assert_eq!(one(&g::bf(0), &[0, 0], z), Some(0));
    assert_eq!(one(&g::bf(14), &[1, -1], z), Some(0));
    assert_eq!(one(&g::bf(13), &[1], z), None);
    // bf16 k = -21 accepted, k = -22 refused.
    let p = g::bf(40);
    let k21 = Bf16 { sign: false, exp: 113, mantissa: 0 };
    let (a21, _) = crate::committed_cast_lean::pair_of(k21, &p).unwrap();
    assert_eq!(one(&p, &[a21, a21], k21), Some(0));
    assert_eq!(one(&p, &[a21, 0], k21), None);
    assert_eq!(one(&p, &[0], Bf16 { sign: false, exp: 112, mantissa: 0 }), None);
    // a fractional bf16 target refuses.
    assert_eq!(one(&g::bf(0), &[8], Bf16 { sign: false, exp: 130, mantissa: 1 }), None);
    // bf16 sh = 55: a = 2^62; w = a - hb gives u = 2^55, truncated to 0 limbs.
    let p = g::bf(62);
    let big = Bf16 { sign: false, exp: 127, mantissa: 0 };
    let (ab, hbb) = crate::committed_cast_lean::pair_of(big, &p).unwrap();
    assert_eq!(one(&p, &[ab - hbb, (1i128 << 62) - 1, ab - hbb], big), Some(0));
    assert_eq!(one(&p, &[ab - hbb - 1], big), None);
    // max exponent: no row at any frac.
    assert_eq!(one(&g::bf(21), &[0], Bf16 { sign: false, exp: 254, mantissa: 127 }), None);
    k += 17;
    k
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2b_gk_edges() {
    assert!(!CASES.is_empty(), "a2b: no G-K edge cases yet (day-0 stub)");
    assert!(crate::gpu_dispatch::kernels_in_binary(), "a2b G-K needs a kernel build");
    #[cfg(feature = "gk_test")]
    let mut cases = embed_edges();
    #[cfg(not(feature = "gk_test"))]
    let mut cases = {
        eprintln!("[A2B-GK-DEV] embed edges need --features gk_test: not run");
        0
    };
    cases += value_edges();
    cases += table_key_case();
    let mc = mirror_cases();
    eprintln!("[A2B-GK-DEV] mirror cases={mc} (K2 forced on)");
    cases += mc;
    cases += zc0_cases();
    let (zok, zstub) = zc_hook_cases();
    eprintln!("[A2B-GK-DEV] zc0 hook cases ok={zok} k3_stub_fallback={zstub}");
    cases += zok;
    eprintln!("[A2B-GK-DEV] zc0 round-0 cases ok");
    for (k, &(bf, f)) in CASES.iter().enumerate() {
        let p = params(bf, f);
        cases += if bf { family::<Bf16>(&p, NVARS, 0xA2B0 + k as u64) } else { family::<Fp8>(&p, NVARS, 0xB2B0 + k as u64) };
    }
    for &(bf, f, nv) in BIG {
        let p = params(bf, f);
        cases += if bf { family::<Bf16>(&p, &[nv], 0xC2B0 + nv as u64) } else { family::<Fp8>(&p, &[nv], 0xD2B0 + nv as u64) };
    }
    // OCP448: device == model == pin at t = 448 2^f; 0x7F/0xFF refused.
    {
        use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
        let _g = Fp8GridOverride::set(Ocp448);
        for (k, &(_, f)) in CASES.iter().enumerate().filter(|(_, c)| !c.0) {
            cases += family::<Fp8>(&params(false, f), &[1, 5, 14], 0xE2B0 + k as u64);
        }
        let p = g::f8(27);
        assert_eq!(p.t(), 448i128 << 27);
        let mx = Fp8 { sign: false, exp: 15, mantissa: 6 };
        assert_eq!(one(&p, &[p.t(), p.t() + 5], mx), Some(2));
        assert_eq!(one(&p, &[-p.t()], Fp8 { sign: true, ..mx }), Some(1));
        assert_eq!(one(&p, &[p.t()], Fp8 { mantissa: 7, ..mx }), None);
        assert_eq!(one(&p, &[-(480i128 << 27)], Fp8 { sign: true, mantissa: 7, ..mx }), None);
        cases += 4;
    }
    // Routing guard: 8-slot fp8 layouts and a direct layout are Shape.
    for p in [g::f8(18), g::f8(26), g::f8(10)] {
        let cs = g::make_case::<Fp8>(&mut g::Rng(7), &p, 4, &[], false);
        assert!(matches!(witness::run(&cs.wide, &g::targets::<Fp8>(&cs.codes_t), &p), Err(DevErr::Shape(_))), "{p:?}");
        cases += 1;
    }
    let t = g::l15_edges(&mut DevChk);
    eprintln!("[A2B-GK-DEV] l15 {t:?}");
    cases += t.twin + t.zc + t.embed;
    // A non-canonical target: Shape, and the pin refuses.
    let p = g::bf(21);
    let bad = [Bf16 { sign: false, exp: 127, mantissa: 200 }];
    assert!(build_witness(&[B::from(0u64)], &bad, &p).is_none());
    assert!(matches!(witness::run(&[B::from(0u64)], &bad, &p), Err(DevErr::Shape(_))));
    eprintln!("[A2B-GK-DEV] edges cases={}", cases + 1);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2b_gk_fallback() {
    assert!(!CASES.is_empty(), "a2b: no G-K fallback cases yet (day-0 stub)");
    let key = "sub.1to1.a2b.witness";
    let mut n_cases = 0;
    for &(bf, f) in CASES.iter().filter(|c| matches!(c.1, 21 | 41)) {
        let p = params(bf, f);
        let mut r = g::Rng(0xFA11 + f as u64);
        for fault in [Fault::Upload, Fault::Kernel, Fault::Download] {
            FAULT.with(|x| x.set(fault));
            let before = census(key);
            let got = if bf {
                let cs = g::make_case::<Bf16>(&mut r, &p, 1 << 10, &[], false);
                let out = g::targets::<Bf16>(&cs.codes_t);
                let h = crate::gpu1to1::a2b::hook_witness(&cs.wide, &out, &p);
                (h.is_none(), build_witness(&cs.wide, &out, &p).is_some())
            } else {
                let cs = g::make_case::<Fp8>(&mut r, &p, 1 << 10, &[3, 9], false);
                let out = g::targets::<Fp8>(&cs.codes_t);
                let h = crate::gpu1to1::a2b::hook_witness(&cs.wide, &out, &p);
                (h.is_none(), build_witness(&cs.wide, &out, &p).is_some())
            };
            FAULT.with(|x| x.set(Fault::None));
            let after = census(key);
            assert_eq!(got, (true, true), "{p:?} {fault:?}: hook must give None, pin a witness");
            assert_eq!(after.launch_failed, before.launch_failed + 1, "{p:?} {fault:?}");
            assert_eq!(after.device, before.device, "{p:?} {fault:?}");
            n_cases += 1;
        }
    }
    eprintln!("[A2B-GK-DEV] fallback cases={n_cases}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2b_census_fires() {
    assert!(!CASES.is_empty(), "a2b: no census case yet (day-0 stub)");
    let key = "sub.1to1.a2b.witness";
    let p = g::bf(21);
    let cs = g::make_case::<Bf16>(&mut g::Rng(0xCE45), &p, 1 << 12, &[], false);
    let out = g::targets::<Bf16>(&cs.codes_t);
    let before = census(key);
    let h = crate::gpu1to1::a2b::hook_witness(&cs.wide, &out, &p);
    let after = census(key);
    let w = h.flatten().expect("hook gave a witness");
    let pin = build_witness(&cs.wide, &out, &p).unwrap();
    forget_all(&w.cols);
    assert!(w.cols == pin.cols && w.exceptions == pin.exceptions);
    assert_eq!(after.device, before.device + 1, "{key} device count");
    assert_eq!(after.launch_failed, before.launch_failed, "{key} launch_failed");
    eprintln!("[A2B-GK-DEV] census {key} device+1");
}
