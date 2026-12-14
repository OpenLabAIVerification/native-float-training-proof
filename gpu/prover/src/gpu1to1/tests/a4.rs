#![cfg(test)]
//! A4: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
#![allow(dead_code, unused_imports)]

use crate::committed_requant::{active_slots, build_witness, lookup_witness, ReqParams};
use crate::gpu1to1::a4;
use crate::gpu1to1::core::{B, E};
use crate::gpu1to1::model::a4::cases::{edge_z, honest, params, Rng};
use crate::gpu1to1::model::a4::{look_plan, model_lookup, model_witness, WitPlan, P};
use crate::gpu1to1::model::a4::model_col_eval;

/// The cases (`edges::a4` adds its own). Each test runs its prefix.
const CASES: &[&str] = &[
    "edges:witness_honest",
    "edges:witness_gate_shape",
    "edges:witness_edge_z",
    "edges:lookup_honest",
    "edges:lookup_dishonest",
    "edges:zc0_round0",
    "fallback:witness",
    "fallback:lookup",
    "fallback:zerocheck",
    "edges:coleval",
    "fallback:coleval",
    "census:witness",
    "census:lookup",
    "edges:l15",
    "edges:site",
    "census:zc0",
    "census:coleval",
    "edges:z27_cutoff",
    "edges:z27_bench",
];

fn run_cases(prefix: &str) -> usize {
    let mut n = 0;
    for c in CASES.iter().filter(|c| c.starts_with(prefix)) {
        eprintln!("[a4 gk] case {c}");
        // cases test the twins; `edges:z27_cutoff` turns the cutoff limits back
        // on
        a4::cut::no_cutoff(true);
        run_case(c);
        a4::cut::no_cutoff(false);
        n += 1;
    }
    n
}

fn gate_params() -> ReqParams {
    crate::committed_requant::attn_params(27, 1u128 << 27).unwrap()
}

/// Device == model == oracle; a refusal is the outer `None`.
fn check_witness(p: &ReqParams, z: &[i128], d: &[u128], cpr: usize) -> bool {
    let o = build_witness(p, z, d, cpr).map(|w| w.cols);
    assert_eq!(model_witness(p, z, d, cpr), o, "model p={p:?}");
    let dev = a4::hook_witness(p, z, d, cpr);
    match (&o, dev) {
        (Some(oc), Some(Some(w))) => assert_eq!(&w.cols, oc, "device p={p:?}"),
        (None, None) => {}
        (o, dev) => panic!("device and oracle disagree: oracle some={} device={:?}", o.is_some(), dev.map(|x| x.is_some())),
    }
    o.is_some()
}

fn dishonest(rng: &mut Rng, n_cols: usize, n: usize) -> Vec<Vec<B>> {
    (0..n_cols)
        .map(|c| {
            (0..n)
                .map(|i| match (i + c) % 5 {
                    0 => B::from(P - 1),
                    1 => B::from(1u64 << 63),
                    2 => B::from(1u64 << 32),
                    _ => rng.b(),
                })
                .collect()
        })
        .collect()
}

fn check_lookup(p: &ReqParams, cols: &[Vec<B>], mu: E) {
    let (sl, w) = active_slots(p);
    let o = lookup_witness(p, cols, mu);
    assert_eq!(model_lookup(&look_plan(&sl, &w).unwrap(), cols, mu), o);
    assert_eq!(a4::hook_lookup_witness(p, cols, mu), Some(o), "device lookup p={p:?}");
}

fn counts(site: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
}

/// Whether a K1 or K3 op is an unimplemented stub (K5: not a fallback then).
fn stub(r: Result<(), crate::gpu1to1::core::DevErr>) -> bool {
    matches!(r, Err(crate::gpu1to1::core::DevErr::Unimplemented(_)))
}

fn k3_mle_stub() -> bool {
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    let a = DevBuf::upload(&[B::from(1u64), B::from(2u64)], Class::Work).unwrap().view();
    let z = E::new(B::from(0u64), B::from(0u64));
    stub(crate::gpu1to1::k3::mle_base(&a, &[vec![z]], Stream::main()).map(|_| ()))
}

fn pin_col_eval(cols: &[Vec<B>], col: usize, pt: &[E]) -> Vec<E> {
    vec![crate::sumcheck_ext::eval_base_at_ext(&cols[col], pt)]
}

/// The full H27 hook vs the host prover on a prior transcript, with its census.
fn check_zc_hook(p: &ReqParams, cols: &[Vec<B>], ncv: usize, d: &[u128], nu: &[E; 10], tau: &[E], seed: u64) {
    let lay = crate::committed_requant::arg_layout(p);
    let n = cols[0].len();
    let mut th = crate::gpu1to1::edges::prior_transcript(seed, 3);
    let (live, at) = crate::committed_requant::zc_rows(&lay, cols, ncv, d, nu, tau);
    let host = crate::sumcheck_ext::prove3_ext_stacked(n, live, &at, &mut th);
    let mut td = crate::gpu1to1::edges::prior_transcript(seed, 3);
    let (z0, s0) = (counts("sub.1to1.a4.zc0"), counts("sub.1to1.k3.sc3"));
    let r = a4::hook_zerocheck(&lay, cols, ncv, d, nu, tau, n, &mut td);
    let (z1, s1) = (counts("sub.1to1.a4.zc0"), counts("sub.1to1.k3.sc3"));
    let r = r.unwrap_or_else(|| panic!("zc n={n} ncv={ncv}: the hook fell back"));
    assert_eq!(format!("{r:?}"), format!("{host:?}"), "zc result n={n} ncv={ncv}");
    assert_eq!(td.digest(), th.digest(), "zc transcript n={n} ncv={ncv}");
    assert_eq!((z1.device, z1.launch_failed), (z0.device + 1, z0.launch_failed), "zc0 census n={n}");
    assert_eq!((s1.device, s1.launch_failed), (s0.device + 1, s0.launch_failed), "sc3 census n={n}");
}

/// Round-0 message and folds of the zc0 kernels vs `stacked_round0`.
fn check_round0(p: &ReqParams, cols: &[Vec<B>], ncv: usize, dd: &[u128], nu: &[E; 10], tau: &[E], live5: bool) {
    use crate::gpu1to1::a4_ffi::{zkml_1to1_a4_zc0_fold, zkml_1to1_a4_zc0_msg};
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    use crate::gpu1to1::model::a4::live_mask;
    use zkml_reduction::committed_cast_lean::eq_weights_ext;
    let to = crate::spec_gl::to_u64;
    let lay = crate::committed_requant::arg_layout(p);
    let n = cols[0].len();
    let (mut live, at) = crate::committed_requant::zc_rows(&lay, cols, ncv, dd, nu, tau);
    live[5] = live5;
    let mut t = crate::transcript::Transcript::new(b"a4-l15-zc0");
    let (rp, r, folds) = crate::sumcheck_ext::stacked_round0(n, live, &at, &mut t);
    let eqv = DevBuf::upload(&eq_weights_ext(tau), Class::Work).unwrap().view();
    let zd = a4::zc_ctx(&lay, cols, ncv, dd, nu, eqv).unwrap();
    let ctx = &*zd.ctx as *const _ as *const std::ffi::c_void;
    let mask = live_mask(&live);
    let mut msg = DevBuf::<u64>::zeroed(8, Class::Work).unwrap();
    // SAFETY: ctx names live buffers of n; msg holds 8 words.
    let rc = unsafe { zkml_1to1_a4_zc0_msg(ctx, n, mask, std::ptr::null_mut(), msg.ptr_mut(), Stream::main().raw()) };
    assert_eq!(rc, 0);
    let want: Vec<u64> = rp.iter().flat_map(|e| [to(e.c0), to(e.c1)]).collect();
    assert_eq!(msg.download().unwrap(), want, "l15 msg n={n} live5={live5}");
    let mut out = DevBuf::<E>::alloc(3 * 8 * (n / 2), Class::Work).unwrap();
    // SAFETY: out holds 3 * 8 * n/2 elements.
    let rc = unsafe { zkml_1to1_a4_zc0_fold(ctx, n, mask, [to(r.c0), to(r.c1)].as_ptr(), out.ptr_mut(), Stream::main().raw()) };
    assert_eq!(rc, 0);
    assert_eq!(out.download().unwrap(), folds.concat(), "l15 folds n={n} live5={live5}");
}

/// `prove_committed_requant` with A4 (and K2, so the mirror is live) on.
#[allow(clippy::too_many_arguments)]
fn site_prove(
    p: &ReqParams,
    nr: usize,
    nc: usize,
    z: &[i128],
    d: &[u128],
    df: &[B],
    attn: &crate::matmul::EvalClaim<E>,
    t: &mut crate::transcript::Transcript,
    private: bool,
    acts: bool,
) -> Option<(crate::matmul::EvalClaim<E>, crate::committed_requant::CommittedRequantProof)> {
    use crate::gpu1to1::flags::{with, Wp};
    let mut out = None;
    with(Wp::K2, true, || {
        with(Wp::A4, true, || {
            out = crate::committed_requant::prove_committed_requant(p, nr, nc, z, d, df, attn, t, private, acts);
        })
    });
    out
}

/// Best of 3 wall times of `f`, in ms.
fn best_ms(mut f: impl FnMut()) -> f64 {
    (0..3)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Each twin against the pin body at its site, per size, with the knob off.
fn bench_z27(rng: &mut Rng) {
    use zkml_reduction::sumcheck_ext::eval_base_at_ext;
    for lg in [8u32, 10, 12, 13, 14, 15, 16, 17, 18, 20, 22] {
        let cols = dishonest(rng, 14, 1usize << lg);
        let pt: Vec<E> = (0..lg as usize).map(|_| rng.e()).collect();
        let pin = best_ms(|| {
            std::hint::black_box(eval_base_at_ext(&cols[7], &pt));
        });
        let dev = best_ms(|| drop(a4::hook_col_eval(&cols, 7, &pt).expect("coleval twin")));
        eprintln!("[A4-BENCH] coleval_one len=2^{lg} pin_ms={pin:.3} hook_ms={dev:.3}");
    }
}

fn run_case(c: &str) {
    let mut rng = Rng(0xA4);
    match c {
        "edges:witness_honest" => {
            let mut some = 0;
            for p in params() {
                for &(rows, cpr) in &[(1usize, 1usize), (4, 8), (16, 16), (3, 32), (2, 1024)] {
                    let (z, d) = honest(&p, &mut rng, rows, cpr);
                    some += check_witness(&p, &z, &d, cpr) as usize;
                }
            }
            assert!(some > 20);
        }
        "edges:witness_gate_shape" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 128, 64);
            assert!(check_witness(&p, &z, &d, 64));
        }
        "edges:witness_edge_z" => {
            let (mut some, mut none) = (0, 0);
            for p in params() {
                for (z, d) in edge_z(&p) {
                    if check_witness(&p, &[z], &[d], 1) { some += 1 } else { none += 1 }
                }
                // one bad element inside an honest block refuses the block
                let (mut z, d) = honest(&p, &mut rng, 4, 8);
                // over (p - 1) / 2, inside the range where the pin's q * d fits i128
                z[17] = i128::MAX >> 1;
                assert!(!check_witness(&p, &z, &d, 8));
                assert!(!check_witness(&p, &z[..31], &d, 8));
            }
            assert!(some > 50 && none > 50, "{some} {none}");
        }
        "edges:lookup_honest" => {
            for p in params() {
                let (z, d) = honest(&p, &mut rng, 8, 16);
                let cols = build_witness(&p, &z, &d, 16).unwrap().cols;
                for mu in [rng.e(), E::new(rng.b(), B::from(0u64)), E::new(B::from(0u64), B::from(0u64))] {
                    check_lookup(&p, &cols, mu);
                }
            }
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 128, 64);
            let w = a4::hook_witness(&p, &z, &d, 64).unwrap().unwrap();
            check_lookup(&p, &w.cols, rng.e());
        }
        "edges:lookup_dishonest" => {
            for p in params() {
                let pl = WitPlan::new(&p).unwrap();
                let cols = dishonest(&mut rng, pl.n_cols, 96);
                check_lookup(&p, &cols, rng.e());
                check_lookup(&p, &cols, E::new(rng.b(), B::from(0u64)));
            }
        }
        "edges:zc0_round0" => {
            use crate::gpu1to1::a4_ffi::{zkml_1to1_a4_zc0_fold, zkml_1to1_a4_zc0_msg};
            use crate::gpu1to1::k2::{Class, DevBuf, Stream};
            use crate::gpu1to1::model::a4::live_mask;
            use zkml_reduction::committed_cast_lean::eq_weights_ext;
            let to = crate::spec_gl::to_u64;
            let mut n_checked = 0;
            for p in params() {
                let lay = crate::committed_requant::arg_layout(&p);
                for &(rows, ncv) in &[(1usize, 1usize), (4, 3), (8, 10)] {
                    let n = rows << ncv;
                    let (z, d) = honest(&p, &mut rng, rows, 1 << ncv);
                    let hc = build_witness(&p, &z, &d, 1 << ncv).unwrap().cols;
                    let dc = dishonest(&mut rng, lay.n_cols, n);
                    let d_bad: Vec<u128> =
                        (0..rows).map(|k| [u128::MAX, 0, P as u128, P as u128 + 5][k % 4]).collect();
                    let tau: Vec<E> = (0..n.trailing_zeros()).map(|_| rng.e()).collect();
                    let nu: [E; 10] = std::array::from_fn(|_| rng.e());
                    for (cols, dd) in [(&hc, &d), (&dc, &d), (&dc, &d_bad)] {
                        for live5 in [true, false] {
                            let (mut live, at) = crate::committed_requant::zc_rows(&lay, cols, ncv, dd, &nu, &tau);
                            live[5] = live5;
                            let mut t = crate::transcript::Transcript::new(b"a4-gk-zc0");
                            let (rp, r, folds) = crate::sumcheck_ext::stacked_round0(n, live, &at, &mut t);
                            let eqv = DevBuf::upload(&eq_weights_ext(&tau), Class::Work).unwrap().view();
                            let zd = a4::zc_ctx(&lay, cols, ncv, dd, &nu, eqv).unwrap();
                            let ctx = &*zd.ctx as *const _ as *const std::ffi::c_void;
                            let mask = live_mask(&live);
                            let mut msg = DevBuf::<u64>::zeroed(8, Class::Work).unwrap();
                            // SAFETY: ctx names live buffers of n; msg holds 8 words.
                            let rc = unsafe {
                                zkml_1to1_a4_zc0_msg(ctx, n, mask, std::ptr::null_mut(), msg.ptr_mut(), Stream::main().raw())
                            };
                            assert_eq!(rc, 0);
                            let want: Vec<u64> = rp.iter().flat_map(|e| [to(e.c0), to(e.c1)]).collect();
                            assert_eq!(msg.download().unwrap(), want, "msg p={p:?} n={n} live5={live5}");
                            let mut out = DevBuf::<E>::alloc(3 * 8 * (n / 2), Class::Work).unwrap();
                            // SAFETY: out holds 3 * 8 * n/2 elements.
                            let rc = unsafe {
                                zkml_1to1_a4_zc0_fold(ctx, n, mask, [to(r.c0), to(r.c1)].as_ptr(), out.ptr_mut(), Stream::main().raw())
                            };
                            assert_eq!(rc, 0);
                            let want: Vec<E> = folds.concat();
                            assert_eq!(out.download().unwrap(), want, "folds p={p:?} n={n} live5={live5}");
                            n_checked += 1;
                        }
                    }
                }
            }
            assert!(n_checked > 30);
        }
        "fallback:witness" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 16, 64);
            let host = build_witness(&p, &z, &d, 64).unwrap().cols;
            for at in [a4::fault::UPLOAD, a4::fault::LAUNCH, a4::fault::DOWNLOAD] {
                let before = counts("sub.1to1.a4.witness");
                a4::fault::set(at);
                let r = a4::hook_witness(&p, &z, &d, 64);
                a4::fault::set(a4::fault::NONE);
                assert!(r.is_none(), "fault {at}: the hook must fall back");
                let after = counts("sub.1to1.a4.witness");
                assert_eq!(after.launch_failed, before.launch_failed + 1, "fault {at}: census");
                assert_eq!(crate::gpu1to1::a4_ffi::clear_error(), 0, "fault {at}: stale CUDA error");
                let again = a4::hook_witness(&p, &z, &d, 64).unwrap().unwrap();
                assert_eq!(again.cols, host, "fault {at}: second call");
            }
        }
        "fallback:lookup" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 16, 64);
            let cols = build_witness(&p, &z, &d, 64).unwrap().cols;
            let mu = rng.e();
            let host = lookup_witness(&p, &cols, mu);
            for at in [a4::fault::UPLOAD, a4::fault::LAUNCH, a4::fault::DOWNLOAD] {
                let before = counts("sub.1to1.a4.lookup");
                a4::fault::set(at);
                let r = a4::hook_lookup_witness(&p, &cols, mu);
                a4::fault::set(a4::fault::NONE);
                assert!(r.is_none(), "fault {at}: the hook must fall back");
                let after = counts("sub.1to1.a4.lookup");
                assert_eq!(after.launch_failed, before.launch_failed + 1, "fault {at}: census");
                assert_eq!(crate::gpu1to1::a4_ffi::clear_error(), 0, "fault {at}: stale CUDA error");
                assert_eq!(a4::hook_lookup_witness(&p, &cols, mu), Some(host.clone()), "fault {at}: second call");
            }
        }
        "fallback:zerocheck" => {
            // Device or not, the result and the transcript equal the host's;
            // a `None` leaves the transcript as it was (the macro's assert).
            use crate::transcript::Transcript;
            let p = gate_params();
            let lay = crate::committed_requant::arg_layout(&p);
            let ncv = 6;
            let (z, d) = honest(&p, &mut rng, 4, 1 << ncv);
            let cols = build_witness(&p, &z, &d, 1 << ncv).unwrap().cols;
            let n = cols[0].len();
            let tau: Vec<E> = (0..n.trailing_zeros()).map(|_| rng.e()).collect();
            let nu: [E; 10] = std::array::from_fn(|_| rng.e());
            let mut th = Transcript::new(b"a4-gk-zc");
            let (live, at) = crate::committed_requant::zc_rows(&lay, &cols, ncv, &d, &nu, &tau);
            let host = crate::sumcheck_ext::prove3_ext_stacked(n, live, &at, &mut th);
            for at_f in [a4::fault::NONE, a4::fault::UPLOAD] {
                let mut td = Transcript::new(b"a4-gk-zc");
                let d0 = td.digest();
                a4::fault::set(at_f);
                let r = a4::hook_zerocheck(&lay, &cols, ncv, &d, &nu, &tau, n, &mut td);
                a4::fault::set(a4::fault::NONE);
                assert_eq!(crate::gpu1to1::a4_ffi::clear_error(), 0, "fault {at_f}: stale CUDA error");
                match r {
                    Some(r) => {
                        assert_ne!(at_f, a4::fault::UPLOAD, "a forced upload error must fall back");
                        assert_eq!(format!("{r:?}"), format!("{host:?}"));
                        assert_eq!(td.digest(), th.digest());
                    }
                    None => assert_eq!(td.digest(), d0, "fault {at_f}: None after a transcript write"),
                }
            }
            // K3 faults: before the first fs3 the hook may refuse; after it, K3 resumes.
            use crate::gpu1to1::k3::{set_fault, Fault};
            let tail_n = (8 * n / 2).trailing_zeros() as usize;
            let pre = [Fault::Upload, Fault::StackedMsg, Fault::StackedNoPost];
            let post = [
                Fault::StackedFold,
                Fault::Launch(0),
                Fault::Launch(tail_n / 2),
                Fault::Launch(tail_n),
                Fault::NoPost(1),
                Fault::Timeout(2),
            ];
            for (i, f) in pre.iter().chain(post.iter()).enumerate() {
                let mut td = Transcript::new(b"a4-gk-zc");
                let d0 = td.digest();
                let (k0, z0) = (counts("sub.1to1.k3.sc3"), counts("sub.1to1.a4.zc0"));
                set_fault(Some(*f));
                let r = a4::hook_zerocheck(&lay, &cols, ncv, &d, &nu, &tau, n, &mut td);
                set_fault(None);
                assert_eq!(crate::gpu1to1::a4_ffi::clear_error(), 0, "k3 {f:?}: stale CUDA error");
                // the injected fault fired: K3 records it on its own key
                let (k1, z1) = (counts("sub.1to1.k3.sc3"), counts("sub.1to1.a4.zc0"));
                assert_eq!(k1.launch_failed, k0.launch_failed + 1, "k3 {f:?}: the fault did not fire");
                let zf = if r.is_some() { 0 } else { 1 };
                assert_eq!(z1.launch_failed, z0.launch_failed + zf, "k3 {f:?}: zc0 census");
                match r {
                    Some(r) => {
                        assert_eq!(format!("{r:?}"), format!("{host:?}"), "k3 {f:?}: result");
                        assert_eq!(td.digest(), th.digest(), "k3 {f:?}: transcript");
                    }
                    None => {
                        assert!(i < pre.len(), "k3 {f:?}: None after the first fs3");
                        assert_eq!(td.digest(), d0, "k3 {f:?}: None after a transcript write");
                    }
                }
            }
        }
        "census:witness" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 4, 64);
            let before = counts("sub.1to1.a4.witness");
            assert!(a4::hook_witness(&p, &z, &d, 64).is_some());
            let after = counts("sub.1to1.a4.witness");
            assert_eq!(after.device, before.device + 1);
            assert_eq!(after.launch_failed, before.launch_failed);
        }
        "census:lookup" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 4, 64);
            let cols = build_witness(&p, &z, &d, 64).unwrap().cols;
            let before = counts("sub.1to1.a4.lookup");
            assert!(a4::hook_lookup_witness(&p, &cols, rng.e()).is_some());
            let after = counts("sub.1to1.a4.lookup");
            assert_eq!(after.device, before.device + 1);
            assert_eq!(after.launch_failed, before.launch_failed);
        }
        "edges:coleval" => {
            let live = !k3_mle_stub();
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 128, 64);
            let hc = build_witness(&p, &z, &d, 64).unwrap().cols;
            let dc = dishonest(&mut rng, hc.len(), hc[0].len());
            let mut sets: Vec<Vec<Vec<B>>> = vec![hc, dc];
            for k in [1usize, 2, 5, 11, 18] {
                sets.push(dishonest(&mut rng, 3, 1 << k));
            }
            let mut n_dev = 0;
            for cols in &sets {
                let k = cols[0].len().trailing_zeros() as usize;
                let pt: Vec<E> = (0..k).map(|_| rng.e()).collect();
                for sel in [0, cols.len() - 1] {
                    let o = pin_col_eval(cols, sel, &pt);
                    assert_eq!(vec![model_col_eval(&cols[sel], &pt)], o, "model k={k} sel={sel}");
                    match a4::hook_col_eval(cols, sel, &pt) {
                        Some(v) => {
                            assert_eq!(v, o, "device k={k} sel={sel}");
                            n_dev += 1;
                        }
                        None => assert!(!live, "coleval k={k}: K3 mle_base is live, the hook must run"),
                    }
                }
                // shape refusals: the host decides
                assert!(a4::hook_col_eval(cols, cols.len(), &pt).is_none());
                assert!(a4::hook_col_eval(cols, 0, &pt[..k - 1]).is_none());
                assert!(a4::hook_col_eval(cols, 0, &[]).is_none());
            }
            if live {
                assert!(n_dev >= 14);
            } else {
                eprintln!("[a4 gk] SKIP coleval device compare: k3-mle-pending (K3 part 2b)");
            }
        }
        "fallback:coleval" => {
            let live = !k3_mle_stub();
            let cols = dishonest(&mut rng, 4, 1 << 10);
            let pt: Vec<E> = (0..10).map(|_| rng.e()).collect();
            let host = pin_col_eval(&cols, 1, &pt);
            for at in [a4::fault::UPLOAD, a4::fault::LAUNCH] {
                let before = counts("sub.1to1.a4.coleval");
                a4::fault::set(at);
                let r = a4::hook_col_eval(&cols, 1, &pt);
                a4::fault::set(a4::fault::NONE);
                assert!(r.is_none(), "fault {at}: the hook must fall back");
                let after = counts("sub.1to1.a4.coleval");
                assert_eq!(after.launch_failed, before.launch_failed + 1, "fault {at}: census");
                assert_eq!(crate::gpu1to1::a4_ffi::clear_error(), 0, "fault {at}: stale CUDA error");
                match a4::hook_col_eval(&cols, 1, &pt) {
                    Some(v) => assert_eq!(v, host, "fault {at}: second call"),
                    None => assert!(!live, "fault {at}: second call"),
                }
            }
        }
        "edges:l15" => {
            // every case of the edges::a4 table through the device
            use crate::gpu1to1::edges::a4::{cases, Kind};
            use crate::gpu1to1::edges::fill_b;
            let (mut nw, mut nsome, mut nl, mut nz) = (0usize, 0usize, 0usize, 0usize);
            for c in cases() {
                match &c.kind {
                    Kind::Witness(w) => {
                        let Some(p) = w.built_params() else { continue };
                        let (z, d) = (w.z_vec(), w.d_vec());
                        nsome += check_witness(&p, &z, &d, w.cpr) as usize;
                        nw += 1;
                    }
                    Kind::Lookup(s) => {
                        for p in [gate_params(), crate::committed_requant::DEPLOYED] {
                            let pl = WitPlan::new(&p).unwrap();
                            let cols: Vec<Vec<B>> =
                                (0..pl.n_cols).map(|i| fill_b(s.col, s.len, s.seed.wrapping_add(i as u64))).collect();
                            check_lookup(&p, &cols, s.mu());
                            nl += 1;
                        }
                    }
                    Kind::ZeroCheck(s) => {
                        let p = gate_params();
                        let nu: [E; 10] = s.nu().try_into().unwrap();
                        let tau = s.tau();
                        let k = s.n.trailing_zeros() as usize;
                        for ncv in [0usize, k] {
                            let (z, d) = honest(&p, &mut rng, s.n >> ncv, 1 << ncv);
                            let cols = build_witness(&p, &z, &d, 1 << ncv).unwrap().cols;
                            check_round0(&p, &cols, ncv, &d, &nu, &tau, s.slot5_live);
                            check_zc_hook(&p, &cols, ncv, &d, &nu, &tau, s.seed);
                            nz += 1;
                        }
                    }
                }
            }
            eprintln!("[a4 gk] l15 witness={nw} (some={nsome}) lookup={nl} zerocheck={nz}");
            assert!(nw > 600 && nsome > 50 && nl >= 60 && nz >= 24, "{nw} {nsome} {nl} {nz}");
        }
        "edges:site" => {
            // The pin site with A4 and K2 on: both arms verify, the fused arm
            // runs HA4c on the device, and the mirror scope drops every
            // column H25 published, also on a refusal before H27.
            use crate::gpu1to1::mirror;
            use crate::matmul::EvalClaim;
            use zkml_reduction::committed_requant_skeleton::round_div;
            let p = gate_params();
            let (nr, nc) = (3usize, 4usize);
            let (z, d) = honest(&p, &mut rng, 1 << nr, 1 << nc);
            let df: Vec<B> = d.iter().map(|&x| B::from(x as u64)).collect();
            let q: Vec<B> = z
                .iter()
                .enumerate()
                .map(|(i, &zi)| crate::stark::requant_ext::embed_i128(round_div(zi, d[i >> nc] as i128)))
                .collect();
            let point: Vec<E> = (0..nr + nc).map(|_| rng.e()).collect();
            let inv = crate::goldilocks::lift(crate::wide::pow2::<B>(-(p.out_frac as i32)));
            let attn = EvalClaim { point: point.clone(), value: crate::sumcheck_ext::eval_base_at_ext(&q, &point) * inv };
            let keys = ["sub.1to1.a4.witness", "sub.1to1.a4.lookup", "sub.1to1.a4.zc0", "sub.1to1.a4.coleval"];
            for (private, acts) in [(false, false), (true, true)] {
                let held = mirror::bytes_held();
                let before: Vec<_> = keys.iter().map(|k| counts(k)).collect();
                let mut tp = crate::transcript::Transcript::new(b"a4-gk-site");
                let (claim, proof) = site_prove(&p, nr, nc, &z, &d, &df, &attn, &mut tp, private, acts)
                    .unwrap_or_else(|| panic!("site prover refused, acts={acts}"));
                assert_eq!(mirror::bytes_held(), held, "R1: columns left in the mirror, acts={acts}");
                let after: Vec<_> = keys.iter().map(|k| counts(k)).collect();
                // the device runs the 2 single columns; column sets run on the host
                let want = [1, 1, 1, if acts { 2 } else { 0 }];
                for (i, k) in keys.iter().enumerate() {
                    assert_eq!(after[i].device - before[i].device, want[i], "{k} device, acts={acts}");
                    assert_eq!(after[i].launch_failed, before[i].launch_failed, "{k} launch_failed, acts={acts}");
                }
                let mut tv = crate::transcript::Transcript::new(b"a4-gk-site");
                let v = zkml_reduction::committed_requant::verify_committed_requant(
                    &p, nr, nc, &d, &df, &attn, &mut tv, &proof, private, acts,
                );
                let v = v.unwrap_or_else(|| panic!("site proof refused by the verifier, acts={acts}"));
                assert_eq!((&v.point, v.value), (&claim.point, claim.value), "emitted claim, acts={acts}");
                if !private {
                    // as-built arm, no pad: the flags-off proof has the same bytes
                    use zkml_reduction::proof_wire::ProofWire;
                    let mut th = crate::transcript::Transcript::new(b"a4-gk-site");
                    let mut host = None;
                    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::A4, false, || {
                        host = crate::committed_requant::prove_committed_requant(
                            &p, nr, nc, &z, &d, &df, &attn, &mut th, private, acts,
                        );
                    });
                    let (hc, hp) = host.expect("host prover");
                    let (mut b1, mut b0) = (Vec::new(), Vec::new());
                    proof.put(&mut b1);
                    hp.put(&mut b0);
                    assert_eq!(b1, b0, "as-built proof bytes, A4 on vs off");
                    assert_eq!((hc.point, hc.value), (claim.point, claim.value));
                    assert_eq!(th.digest(), tp.digest(), "as-built transcript, A4 on vs off");
                }
            }
            // a refusal between H25 and H27 leaves no column behind
            let bad = EvalClaim { point: point[1..].to_vec(), value: attn.value };
            let held = mirror::bytes_held();
            let w0 = counts("sub.1to1.a4.witness");
            let mut tp = crate::transcript::Transcript::new(b"a4-gk-site");
            assert!(site_prove(&p, nr, nc, &z, &d, &df, &bad, &mut tp, true, true).is_none());
            assert_eq!(counts("sub.1to1.a4.witness").device, w0.device + 1, "H25 ran before the refusal");
            assert_eq!(mirror::bytes_held(), held, "R1: columns left in the mirror after a refusal");
        }
        "census:zc0" => {
            let p = gate_params();
            let (z, d) = honest(&p, &mut rng, 4, 64);
            let cols = build_witness(&p, &z, &d, 64).unwrap().cols;
            let tau: Vec<E> = (0..cols[0].len().trailing_zeros()).map(|_| rng.e()).collect();
            let nu: [E; 10] = std::array::from_fn(|_| rng.e());
            check_zc_hook(&p, &cols, 6, &d, &nu, &tau, 7);
        }
        "census:coleval" => {
            let cols = dishonest(&mut rng, 3, 1 << 9);
            let pt: Vec<E> = (0..9).map(|_| rng.e()).collect();
            let before = counts("sub.1to1.a4.coleval");
            assert_eq!(a4::hook_col_eval(&cols, 1, &pt), Some(pin_col_eval(&cols, 1, &pt)));
            let after = counts("sub.1to1.a4.coleval");
            assert_eq!(after.device, before.device + 1);
            assert_eq!(after.launch_failed, before.launch_failed);
        }
        "edges:z27_cutoff" => {
            // the hook declines below its limit (no census record, the pin
            // body runs) and answers the pin value at the limit
            a4::cut::no_cutoff(false);
            let min = a4::COLEVAL_ONE_MIN;
            // the limit is a column length, a power of 2
            for (n, on) in [(min / 2, false), (min, true)] {
                let before = counts("sub.1to1.a4.coleval");
                let lg = n.trailing_zeros() as usize;
                let cols = dishonest(&mut rng, 2, 1 << lg);
                let pt: Vec<E> = (0..lg).map(|_| rng.e()).collect();
                let r = a4::hook_col_eval(&cols, 1, &pt);
                if let Some(v) = &r {
                    assert_eq!(v, &pin_col_eval(&cols, 1, &pt), "cutoff coleval n={n}");
                }
                let after = counts("sub.1to1.a4.coleval");
                assert_eq!(r.is_some(), on, "coleval n={n}: twin runs only from {min}");
                assert_eq!(after.device, before.device + on as u64, "coleval n={n}: census");
                assert_eq!(after.launch_failed, before.launch_failed, "coleval n={n}: no fallback");
            }
        }
        "edges:z27_bench" => {
            // Bench (A4_BENCH=1; not timing of record): hook vs pin body
            if std::env::var("A4_BENCH").ok().as_deref() != Some("1") {
                return;
            }
            bench_z27(&mut rng);
        }
        other => panic!("a4: unknown case {other}"),
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a4_gk_edges() {
    assert!(!CASES.is_empty(), "a4: no G-K edge cases yet (day-0 stub)");
    assert!(run_cases("edges:") > 0);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a4_gk_fallback() {
    assert!(!CASES.is_empty(), "a4: no G-K fallback cases yet (day-0 stub)");
    assert!(run_cases("fallback:") > 0);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a4_census_fires() {
    assert!(!CASES.is_empty(), "a4: no census case yet (day-0 stub)");
    assert!(run_cases("census:") > 0);
}
