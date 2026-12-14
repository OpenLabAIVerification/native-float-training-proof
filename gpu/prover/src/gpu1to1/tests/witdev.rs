// KAT of the device cast witness against the host references (separate
// author: D1's quantize_ref and quantize_bf16_ref). Every code must match.
use crate::gpu1to1::ak3::Eng;
use crate::gpu1to1::core::B;
use crate::gpu1to1::k2::Class;
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::witdev::*;
use zkml_reduction::cast_exact_ref::bf16::quantize_bf16_ref;
use zkml_reduction::cast_exact_ref::{quantize_ref, CastSpec};

const P: u64 = 0xFFFF_FFFF_0000_0001;

/// The B1 stash is process-global: the tests that read its length or its entries run one at a time.
static STASH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn stash_guard() -> std::sync::MutexGuard<'static, ()> {
    STASH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn field(v: i64) -> u64 {
    if v >= 0 { v as u64 } else { P - v.unsigned_abs() }
}

fn a_of(c: u32) -> i128 {
    if c < 8 { 2 * c as i128 } else { ((8 + (c & 7)) as i128) << (c >> 3) }
}

fn fp8_edges(f: u32, out: &mut Vec<i64>) {
    for c in 0..126u32 {
        let s = a_of(c) + a_of(c + 1);
        let mid = (s << (f - 10)) / 2;
        for d in [-2i128, -1, 0, 1, 2] {
            out.push((mid + d) as i64);
        }
        out.push((a_of(c) << (f - 10)) as i64);
    }
    out.push((448i128 << f) as i64);
}

fn bf16_edges(f: u32, out: &mut Vec<i64>) {
    let m = if f >= 14 { (1i64 << (f - 14)) - 1 } else { 0 };
    out.extend([0, 1, m, m + 1, m + 2]);
    for k in 0..(62 - 8) {
        let base = 1i128 << k;
        for d in [-1i128, 0, 1] {
            out.push((base + d) as i64);
        }
        for j in [1i128, 127, 255] {
            let mid = (base * (256 + j) / 256) as i64;
            out.extend([mid - 1, mid, mid + 1]);
        }
    }
}

/// x = v / 2^wf in the field, so that w = x 2^wf = v.
fn x_words(vals: &[i64], wf: u32) -> Vec<u64> {
    let inv = {
        let mut r = 1u128;
        let (mut b, mut e) = (2u128, (P - 2) as u128);
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % P as u128;
            }
            b = b * b % P as u128;
            e >>= 1;
        }
        r
    };
    let mut ip = 1u128;
    for _ in 0..wf {
        ip = ip * inv % P as u128;
    }
    vals.iter().map(|&v| (field(v) as u128 * ip % P as u128) as u64).collect()
}

fn run(eng: &Eng, vals: &[i64], wf: u32, ty: i32, f: u32, nonsat: Option<u64>, port: Option<&[u64]>) -> Result<(Vec<u64>, Vec<u32>), WitErr> {
    run_in(eng, vals, wf, ty, f, nonsat, port, None)
}

/// `held`: the profile of the held entry point (`site_held_at` with both LIFTED rows of the test table); the
/// witness is read back by the test only (the library download is open-only).
#[allow(clippy::too_many_arguments)]
fn run_in(eng: &Eng, vals: &[i64], wf: u32, ty: i32, f: u32, nonsat: Option<u64>, port: Option<&[u64]>, held: Option<zkml_verifier::profile::Profile>) -> Result<(Vec<u64>, Vec<u32>), WitErr> {
    let xs = x_words(vals, wf);
    let sb = eng.upload(&xs).map_err(WitErr::Dev)?;
    let xb = DevView::<B>::from_raw(sb.ptr() as usize, xs.len(), Class::Persist);
    match held {
        None => {
            let dw = site(eng, &xb, ty, wf, f, nonsat, port)?;
            let (w, c) = dw.download_host(eng)?;
            Ok((w.to_vec(), c.to_vec()))
        }
        Some(p) => {
            let dw = site_held_at(p, &HELD_ROWS, eng, &xb, ty, wf, f, nonsat, port)?;
            let w = dw.w.download_on(eng.stream()).map_err(WitErr::Dev)?;
            let c = dw.code.download_on(eng.stream()).map_err(WitErr::Dev)?;
            Ok((w[..dw.n].to_vec(), crate::gpu1to1::ak3_b1::u32s(&c, dw.n)))
        }
    }
}

/// A LIFTED table for the tests of the held entry point: both flags, a test sha and a SIGS row text.
const HELD_ROWS: [(&str, &str, &str); 2] = [("ZKML_WITDEV", "test", "sigs"), ("ZKML_WITDEV_HOLD", "test", "sigs")];

/// The device witness of `vals` (a power-of-two count) with no download.
fn cast_dev(eng: &Eng, vals: &[i64], ty: i32, f: u32) -> DevCastWitness {
    let xs: Vec<u64> = vals.iter().map(|&v| field(v)).collect();
    let sb = eng.upload(&xs).expect("upload");
    let xb = DevView::<B>::from_raw(sb.ptr() as usize, xs.len(), Class::Persist);
    site(eng, &xb, ty, 0, f, None, None).expect("site")
}

fn small_vals(seed: u64, n: usize) -> Vec<i64> {
    let mut r = Rng(seed);
    (0..n).map(|_| (r.next() % 2001) as i64 - 1000).collect()
}

fn pad(mut v: Vec<i64>) -> Vec<i64> {
    let n = v.len().next_power_of_two();
    v.resize(n, 0);
    v
}

fn check(eng: &Eng, vals: Vec<i64>, wf: u32, ty: i32, f: u32) {
    check_in(eng, vals, wf, ty, f, None)
}

fn check_in(eng: &Eng, mut vals: Vec<i64>, wf: u32, ty: i32, f: u32, held: Option<zkml_verifier::profile::Profile>) {
    let both: Vec<i64> = vals.iter().flat_map(|&v| [v, -v]).collect();
    vals = pad(both);
    let (w, c) = run_in(eng, &vals, wf, ty, f, None, None, held).unwrap_or_else(|e| panic!("ty {ty} f {f} wf {wf}: {e:?}"));
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(w[i], field(v), "w ty {ty} f {f} wf {wf} v {v}");
        let r = if ty == TY_FP8 { quantize_ref(CastSpec::OCP448, v as i128, f) as u32 } else { quantize_bf16_ref(v as i128, f) as u32 };
        assert_eq!(c[i], r, "code ty {ty} f {f} wf {wf} v {v}: dev {:#x} ref {:#x}", c[i], r);
    }
}

#[test]
fn fp8_codes_match_the_reference() {
    let eng = Eng::new().expect("engine");
    let mut r = Rng(0x9E3779B97F4A7C15);
    for f in [10u32, 11, 17, 24, 30, 37, 45, 52, 53] {
        let t = (448i128 << f).min((1i128 << 62) - 1) as i64;
        let mut v = Vec::new();
        fp8_edges(f, &mut v);
        v.retain(|&x| x.abs() <= t);
        for _ in 0..(1 << 16) {
            let m = (r.next() % (t as u64 + 1)) >> (r.next() % 40);
            v.push(m as i64);
        }
        for wf in [0u32, 5, 22] {
            check(&eng, v.clone(), wf, TY_FP8, f);
        }
    }
}

#[test]
fn bf16_codes_match_the_reference() {
    let eng = Eng::new().expect("engine");
    let mut r = Rng(0xD1B54A32D192ED03);
    for f in [10u32, 13, 14, 15, 21, 30, 40, 53] {
        let mut v = Vec::new();
        bf16_edges(f, &mut v);
        v.retain(|&x| x >= 0 && x < 1i64 << 62);
        for _ in 0..(1 << 16) {
            v.push(((r.next() >> 2) >> (r.next() % 60)) as i64 & ((1i64 << 62) - 1));
        }
        for wf in [0u32, 7, 22] {
            check(&eng, v.clone(), wf, TY_BF16, f);
        }
    }
}

#[test]
fn refusals_keep_their_names() {
    let eng = Eng::new().expect("engine");
    let f = 20u32;
    let t = 448i64 << f;
    let ok = pad(vec![0, 1, t, -t]);
    assert!(run(&eng, &ok, 0, TY_FP8, f, Some(448u64 << f), None).is_ok());
    let bad = pad(vec![0, 1, t + 1]);
    assert!(matches!(run(&eng, &bad, 0, TY_FP8, f, Some(448u64 << f), None), Err(WitErr::NonSat)));
    // the same value without the scan is in no fiber
    assert!(matches!(run(&eng, &bad, 0, TY_FP8, f, None, None), Err(WitErr::Fiber(_))));
    let big = pad(vec![0, (1i64 << 62) + 5]);
    assert!(matches!(run(&eng, &big, 0, TY_BF16, f, None, None), Err(WitErr::Fiber(_))));
}

#[test]
fn a_capped_bound_keeps_its_cap_and_refuses_above_it() {
    let eng = Eng::new().expect("engine");
    let f = 20u32;
    let cap = 112u64 << f;
    let c = cap as i64;
    let ok = pad(vec![0, 1, c, -c]);
    assert!(run(&eng, &ok, 0, TY_FP8, f, Some(cap), None).is_ok());
    // 1 above the cap is in a fiber of the full table and a NonSat refusal under the cap
    let bad = pad(vec![0, 1, c + 1]);
    assert!(matches!(run(&eng, &bad, 0, TY_FP8, f, Some(cap), None), Err(WitErr::NonSat)));
    let neg = pad(vec![0, -c - 1]);
    assert!(matches!(run(&eng, &neg, 0, TY_FP8, f, Some(cap), None), Err(WitErr::NonSat)));
    // the same values pass at the full bound of 448
    assert!(run(&eng, &bad, 0, TY_FP8, f, Some(448u64 << f), None).is_ok());
}

#[test]
fn the_port_compare_counts_mismatches_and_accepts_signed_zero() {
    let eng = Eng::new().expect("engine");
    let f = 20u32;
    let vals = pad(vec![0, 1 << 10, 3 << 19, -(5 << 18), 1 << 22]);
    let (_, c) = run(&eng, &vals, 0, TY_FP8, f, None, None).unwrap();
    let mut port: Vec<u16> = c.iter().map(|&x| x as u16).collect();
    port[0] = 0x80; // -0 against +0 is equal
    let pk = pack_port(port.iter().copied());
    assert!(run(&eng, &vals, 0, TY_FP8, f, None, Some(&pk)).is_ok());
    port[2] ^= 1;
    port[3] ^= 2;
    let pk = pack_port(port.iter().copied());
    assert!(matches!(run(&eng, &vals, 0, TY_FP8, f, None, Some(&pk)), Err(WitErr::Port(2))));
}

#[test]
fn b1_cells_are_the_signed_lift_and_the_scan_runs_once() {
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    let vals: Vec<i64> = (0..n).map(|_| ((r.next() >> 20) as i64 % (1 << 30)) - (1 << 29)).collect();
    for wf in [0u32, 9] {
        let mut ip = 1u128;
        let inv = (P as u128 + 1) / 2;
        for _ in 0..wf {
            ip = ip * inv % P as u128;
        }
        let xs: Vec<u64> = vals.iter().map(|&v| (field(v) as u128 * ip % P as u128) as u64).collect();
        let sb = eng.upload(&xs).unwrap();
        let xv = DevView::<B>::from_raw(sb.ptr() as usize, n, Class::Persist);
        let d = b1_site(&eng, &xv, wf, n_c, n_b).unwrap_or_else(|e| panic!("wf {wf}: {e:?}"));
        let c = d.cells.download_on(eng.stream()).unwrap();
        for i in 0..n {
            assert_eq!(c[i] as i64, vals[i], "cell {i} wf {wf}");
        }
        assert!(d.cols.f >= d.cols.f_lo);
    }
}

fn b1_input(n: usize, seed: u64) -> Vec<i64> {
    let mut r = Rng(seed);
    (0..n).map(|_| ((r.next() >> 20) as i64 % (1 << 30)) - (1 << 29)).collect()
}

fn b1_dev(eng: &Eng, vals: &[i64], n_c: u32, n_b: u32) -> DevB1 {
    let xs: Vec<u64> = vals.iter().map(|&v| field(v)).collect();
    let sb = eng.upload(&xs).unwrap();
    let xv = DevView::<B>::from_raw(sb.ptr() as usize, vals.len(), Class::Persist);
    b1_site(eng, &xv, 0, n_c, n_b).unwrap_or_else(|e| panic!("{e:?}"))
}

#[test]
fn the_device_b1_columns_equal_the_host_b1_witness() {
    use zkml_reduction::cast_exact_ref::CastSpec;
    use zkml_reduction::skel::b1p::B1Layer;
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    let nb = 1usize << n_b;
    for seed in [0x1234_5678_9ABC_DEF1u64, 0x0BAD_CAFE_F00D_1234] {
        let vals = b1_input(n, seed);
        let w: Vec<i128> = vals.iter().map(|&v| v as i128).collect();
        let host = B1Layer::build(CastSpec::OCP448, n_c as usize, &w).expect("host b1 witness");
        let d = b1_dev(&eng, &vals, n_c, n_b);
        assert_eq!((d.cols.f, d.cols.f_lo), (host.f(), host.f_lo()), "F and F_lo");
        let down = |b: &crate::gpu1to1::ak3::ScrubBuf, len: usize| -> Vec<u64> { b.download_on(eng.stream()).unwrap()[..len].to_vec() };
        let fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap(), nb);
        assert_eq!(fb, host.wit.fb, "block fracs");
        let c = &host.wit.cols;
        assert_eq!(down(&d.cols.oh, n), c.oh, "oh");
        for (name, dev, h) in [
            ("sig", &d.cols.sig, &c.sig),
            ("v", &d.cols.v, &c.v),
            ("t", &d.cols.t, &c.t),
            ("l0", &d.cols.l0, &c.l0),
            ("l1", &d.cols.l1, &c.l1),
            ("l2", &d.cols.l2, &c.l2),
            ("p_hi", &d.cols.phi, &c.p_hi),
            ("p_lo", &d.cols.plo, &c.p_lo),
        ] {
            assert_eq!(&down(dev, nb), h, "B1 column {name}");
        }
    }
}

#[test]
fn a_stale_stash_entry_is_replaced_never_read() {
    let _g = stash_guard();
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    clear_b1();
    let (a, b) = (b1_input(n, 11), b1_input(n, 22));
    assert_ne!(a, b);
    let key: B1Id = (3, 8, 0);
    stash_b1(key, b1_dev(&eng, &a, n_c, n_b));
    // a later layer reuses the address: its entry must win and the old one must go
    stash_b1(key, b1_dev(&eng, &b, n_c, n_b));
    assert_eq!(stash_len(), 1, "the stale entry was dropped at the push");
    let got = take_b1(key).expect("entry");
    let cells = got.cells.download_on(eng.stream()).unwrap();
    assert!(cells[..n].iter().zip(&b).all(|(&c, &v)| c as i64 == v), "the newer layer's cells are read");
    assert!(take_b1(key).is_none());
    // the layer end removes an entry nobody took
    stash_b1(key, b1_dev(&eng, &a, n_c, n_b));
    forget_b1(key);
    assert!(take_b1(key).is_none());
    assert_eq!(stash_len(), 0);
}

#[test]
fn with_b1_borrows_and_leaves_the_entry() {
    let _g = stash_guard();
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    clear_b1();
    let a = b1_input(n, 33);
    let key: B1Id = (4, 8, 0);
    assert!(with_b1(key, |_| ()).is_none());
    stash_b1(key, b1_dev(&eng, &a, n_c, n_b));
    let f = with_b1(key, |d| (d.cols.f, d.cols.n_b)).expect("entry");
    assert_eq!(f.1, n_b);
    assert_eq!(stash_len(), 1, "borrowing does not take the entry");
    assert!(take_b1(key).is_some());
    assert!(with_b1(key, |_| ()).is_none());
}

#[test]
fn entries_of_different_layers_never_mix() {
    let _g = stash_guard();
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    clear_b1();
    let (a, b) = (b1_input(n, 44), b1_input(n, 55));
    // same kind and instance, 2 layers alive at once (an early build of the next layer)
    stash_b1((5, 8, 0), b1_dev(&eng, &a, n_c, n_b));
    stash_b1((6, 8, 0), b1_dev(&eng, &b, n_c, n_b));
    assert_eq!(stash_len(), 2, "a push of another layer replaces nothing");
    let cells_of = |d: &DevB1| d.cells.download_on(eng.stream()).unwrap();
    let got6 = take_b1((6, 8, 0)).expect("layer 6");
    assert!(cells_of(&got6)[..n].iter().zip(&b).all(|(&c, &v)| c as i64 == v), "layer 6 reads its own cells");
    let got5 = take_b1((5, 8, 0)).expect("layer 5");
    assert!(cells_of(&got5)[..n].iter().zip(&a).all(|(&c, &v)| c as i64 == v), "layer 5 reads its own cells");
    assert!(take_b1((7, 8, 0)).is_none() && stash_len() == 0);
}

#[test]
fn the_b1_operand_check_accepts_the_port_value_and_counts_a_flip() {
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    let nb = 1usize << n_b;
    let vals = b1_input(n, 77);
    let d = b1_dev(&eng, &vals, n_c, n_b);
    let fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap(), nb);
    // 2^-F in the field
    let half = (P as u128 + 1) / 2;
    let mut inv_f = 1u128;
    for _ in 0..d.cols.f {
        inv_f = inv_f * half % P as u128;
    }
    // the port's h_op: VAL(code at the block frac) 2^-F, the code from D1's quantizer
    let mut hop: Vec<u64> = (0..n)
        .map(|x| {
            let f = fb[x >> n_c];
            let code = quantize_ref(CastSpec::OCP448, vals[x] as i128, f) as u32;
            let mag = ((zkml_reduction::cast_exact_ref::mag10((code & 127) as u8) as i128) << (f - 10)) as u128;
            let vf = if mag == 0 { 0 } else if code & 128 != 0 { P as u128 - mag } else { mag };
            (vf * inv_f % P as u128) as u64
        })
        .collect();
    let up = |h: &[u64]| {
        let sb = eng.upload(h).unwrap();
        let v = DevView::<B>::from_raw(sb.ptr() as usize, h.len(), Class::Persist);
        (sb, v)
    };
    let (_keep, v) = up(&hop);
    b1_operand_check(&eng, &d, &v, inv_f as u64).expect("the port value is accepted");
    hop[5] ^= 1;
    let (_keep2, v2) = up(&hop);
    assert!(matches!(b1_operand_check(&eng, &d, &v2, inv_f as u64), Err(WitErr::Operand(1))));
}

#[test]
fn the_ledger_checks_accept_the_port_and_refuse_each_mutant_by_name() {
    let fb = vec![14u32, 16, 15, 14];
    let ok = |fb: &[u32], f, f_lo, hf, hs| b1_ledger_check(fb, &fb_ref(), f, f_lo, hf, hs);
    fn fb_ref() -> Vec<u32> {
        vec![14u32, 16, 15, 14]
    }
    assert!(ok(&fb, 16, 14, 16, 11).is_ok(), "the honest case");
    let mut one_off = fb.clone();
    one_off[2] += 1;
    assert_eq!(ok(&one_off, 16, 14, 16, 11), Err("skel full: B1 block fracs and the port's disagree"));
    assert_eq!(ok(&fb, 17, 14, 16, 11), Err("skel full: B1 F and mlp.h_op disagree"));
    assert_eq!(ok(&fb, 16, 14, 16, 12), Err("skel full: B1 F - F_lo + 9 and mlp.h_op_s disagree"));
}

#[test]
fn the_committed_cast_code_equals_the_operand_codes_of_d1() {
    // AK3B1's cast (the committed idx and code) against D1's quantizer at every block frac: the same
    // reference the operand kernel is tested against, so the two device paths agree through D1.
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    let nb = 1usize << n_b;
    let vals = b1_input(n, 91);
    let d = b1_dev(&eng, &vals, n_c, n_b);
    let fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap(), nb);
    let legs = crate::gpu1to1::ak3_b1::cast_legs(&eng, &d.cells, &d.cols).expect("cast legs");
    let code = crate::gpu1to1::ak3_b1::u32s(&legs.code.download_on(eng.stream()).unwrap(), n);
    for x in 0..n {
        let r = quantize_ref(CastSpec::OCP448, vals[x] as i128, fb[x >> n_c]) as u32;
        assert_eq!(code[x], r, "committed code at cell {x}");
    }
}

#[test]
fn a_dropped_layer_state_takes_its_own_unread_entry_and_no_other() {
    let _g = stash_guard();
    // K = 0: every layer is built at P2 and no begin follows; the entry must not outlive the layer state.
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    clear_b1();
    let mut epochs = Vec::new();
    for layer in 0..3u16 {
        let mut d = b1_dev(&eng, &b1_input(n, 100 + u64::from(layer)), n_c, n_b);
        let e = next_epoch();
        d.epoch = e;
        epochs.push(e);
        stash_b1((layer, 8, 0), d);
    }
    assert_eq!(stash_len(), 3);
    forget_epoch(1, epochs[1]);
    assert_eq!(stash_len(), 2, "only layer 1 went");
    assert!(take_b1((1, 8, 0)).is_none());
    assert!(take_b1((0, 8, 0)).is_some() && take_b1((2, 8, 0)).is_some());
    assert_eq!(stash_len(), 0);
}

#[test]
fn a_stale_state_dropped_after_a_rebuild_keeps_the_new_entry() {
    let _g = stash_guard();
    // The order of MT14 Y1: layer 4 is rebuilt (new entry), THEN the old state of layer 4 drops.
    let eng = Eng::new().expect("engine");
    let (n_c, n_b) = (3u32, 4u32);
    let n = 1usize << (n_c + n_b);
    clear_b1();
    let (old_vals, new_vals) = (b1_input(n, 201), b1_input(n, 202));
    let mut d_old = b1_dev(&eng, &old_vals, n_c, n_b);
    let e_old = next_epoch();
    d_old.epoch = e_old;
    stash_b1((4, 8, 0), d_old);
    let mut d_new = b1_dev(&eng, &new_vals, n_c, n_b);
    let e_new = next_epoch();
    d_new.epoch = e_new;
    stash_b1((4, 8, 0), d_new); // replaces the old entry at the push
    forget_epoch(4, e_old); // the old state drops late: it must not take the new entry
    assert_eq!(stash_len(), 1, "the new entry survives the stale drop");
    let got = take_b1((4, 8, 0)).expect("new entry");
    let cells = got.cells.download_on(eng.stream()).unwrap();
    assert!(cells[..n].iter().zip(&new_vals).all(|(&c, &v)| c as i64 == v), "it is the new build's cells");
    // and the new state's own drop removes it
    let mut d3 = b1_dev(&eng, &new_vals, n_c, n_b);
    d3.epoch = e_new;
    stash_b1((4, 8, 0), d3);
    forget_epoch(4, e_new);
    assert_eq!(stash_len(), 0);
}

#[test]
fn a_cast_stash_entry_is_taken_once_replaced_on_push_and_dropped_by_its_epoch() {
    let _g = stash_guard();
    let eng = Eng::new().expect("engine");
    clear_b1();
    let n = 64usize;
    let (a, b) = (small_vals(5, n), small_vals(6, n));
    let key: B1Id = (5, 0x10, 2);
    let e1 = next_epoch();
    stash_cast(key, e1, cast_dev(&eng, &a, TY_FP8, 12));
    let e2 = next_epoch();
    stash_cast(key, e2, cast_dev(&eng, &b, TY_FP8, 12)); // a rebuild replaces the stale entry at the push
    assert_eq!(cast_stash_len(), 1, "the stale entry was dropped at the push");
    forget_epoch(5, e1); // the old layer state drops late: it must not take the new entry
    assert_eq!(cast_stash_len(), 1, "a stale drop keeps the new build's entry");
    let got = take_cast(key).expect("the newer entry");
    let (w, _) = got.download_host(&eng).unwrap();
    assert!(w.iter().zip(&b).all(|(&x, &v)| x == field(v)), "it is the newer build's witness");
    assert!(take_cast(key).is_none(), "taken once");
    // an unread entry goes with its own layer state and no other
    stash_cast((5, 0x10, 3), e2, cast_dev(&eng, &a, TY_FP8, 12));
    stash_cast((6, 0x10, 3), e2, cast_dev(&eng, &a, TY_FP8, 12));
    forget_epoch(5, e2);
    assert_eq!(cast_stash_len(), 1, "only layer 5's entry went");
    assert!(take_cast((6, 0x10, 3)).is_some());
    stash_cast(key, e2, cast_dev(&eng, &a, TY_FP8, 12));
    clear_b1();
    assert_eq!(cast_stash_len(), 0, "the proof end clears the cast stash too");
}

/// ZKML_WITDEV, ZKML_WITDEV_B1SKIP and ZKML_WITDEV_HOLD run only under the open profile: each is refused
/// by name under every private profile (the hiding modes 0 and 7 of spec 11.1) at its own predicate in
/// `skel/full.rs`, which no longer depends on the text of the guard in `build()`; the open profile is the
/// positive control, and the scan fails on a copy with the guard removed.
#[test]
fn the_skip_and_hold_paths_are_refused_under_every_private_profile() {
    use crate::v4_route::flag_open_only_at;
    use zkml_verifier::profile::Profile;
    for name in ["ZKML_WITDEV", "ZKML_WITDEV_B1SKIP", "ZKML_WITDEV_HOLD"] {
        assert_eq!(flag_open_only_at(name, true, Profile::Open), Ok(true), "{name}: the open profile runs");
        let lifted = crate::v4_route::LIFTED.iter().any(|r| r.0 == name && !r.1.is_empty() && !r.2.is_empty());
        for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            if lifted && name != "ZKML_WITDEV_B1SKIP" {
                // a lifted flag passes by itself and is refused by the mix screen unless the whole listed mix is set
                assert_eq!(flag_open_only_at(name, true, pr), Ok(true), "{name} lifted under {}", pr.name());
                let t = crate::v4_route::screen_open_only_flags_at(pr, |n| n == name).err().expect("alone: refused by the mix screen");
                assert!(t.starts_with("ZKML_WITDEV refused: ") && t.contains(pr.name()), "{t}");
                continue;
            }
            let t = flag_open_only_at(name, true, pr).err().expect("refused");
            assert!(t.starts_with(&format!("{name} refused: the new-design layer runs only under the `open` privacy profile")), "{t}");
        }
    }
    let src = include_str!("../../skel/full.rs");
    for (f, g) in [("fn site_hold(", "flag_open_only(\"ZKML_WITDEV_HOLD\")"), ("fn b1_host_skip(", "flag_open_only(\"ZKML_WITDEV_B1SKIP\")"), ("fn witdev_on(", "flag_open_only(\"ZKML_WITDEV\")")] {
        let body = &src[src.find(f).unwrap_or_else(|| panic!("{f} in full.rs"))..];
        let end = body.find("\n}\n").expect("end of fn");
        assert!(body[..end].contains(g), "{f}: the open-only guard `{g}` is gone");
        // Positive control: the same scan on a copy without the guard fails.
        assert!(!body[..end].replace(g, "REMOVED").contains(g), "{f}: the scan cannot see a removed guard");
    }
}

/// Lines holding a secret host copy site that no `secret_host_copy(` call precedes within 3 lines.
fn uncounted_sites(src: &str, needles: &[&str]) -> (usize, Vec<usize>) {
    let ls: Vec<&str> = src.lines().collect();
    let (mut hits, mut bad) = (0, Vec::new());
    for (i, l) in ls.iter().enumerate() {
        if l.trim_start().starts_with("//") || !needles.iter().any(|n| l.contains(n)) {
            continue;
        }
        hits += 1;
        if !ls[i.saturating_sub(3)..=i].iter().any(|p| p.contains("secret_host_copy(")) {
            bad.push(i + 1);
        }
    }
    (hits, bad)
}

/// R-201 / R-284: each host copy of secret-class data in the WITDEV sites is counted, and its buffer is a
/// `SecretVec`. Without the counter call the scan fails (planted control below).
#[test]
fn every_witdev_secret_host_copy_is_counted_and_scrubbed() {
    let full = include_str!("../../skel/full.rs");
    let body = |f: &str| {
        let t = &full[full.find(f).unwrap_or_else(|| panic!("{f} in full.rs"))..];
        t[..t.find("\n}\n").expect("end of fn")].to_string()
    };
    let src = format!("{}\n{}", body("fn witdev_site("), body("fn witdev_b1_early("));
    let src = src.as_str();
    let needles = ["let v: Vec<u64> = if o.is_empty()", "p.download_base(&mlp.h)"];
    let (hits, bad) = uncounted_sites(src, &needles);
    assert_eq!(hits, 3, "2 port packs, the b1 early mlp.h download");
    let wsrc = include_str!("../witdev.rs");
    let (dh, dbad) = uncounted_sites(wsrc, &["self.w.download_on("]);
    assert!((dh, dbad.len()) == (1, 0), "download_host counts its own copy: {dh} {dbad:?}");
    assert!(bad.is_empty(), "uncounted secret host copies at full.rs lines {bad:?}");
    assert!(src.contains("(SecretVec<u64>, SecretVec<u32>, [f64; 4])"), "the D2H result is scrubbed at drop");
    // Positive control: the same text without the counter calls is caught at every site.
    let planted = src.replace("secret_host_copy(", "not_counted(");
    assert_eq!(uncounted_sites(&wsrc.replace("secret_host_copy(", "x("), &["self.w.download_on("]).1.len(), 1);
    let (h2, b2) = uncounted_sites(&planted, &needles);
    assert_eq!((h2, b2.len()), (3, 3), "the scan cannot see a removed counter");
}

/// A downloaded witness counts 1 host copy; a held entry (taken, never downloaded) counts 0.
#[test]
fn a_held_cast_adds_no_host_copy_and_a_download_adds_one() {
    let eng = Eng::new().expect("engine");
    let a: Vec<i64> = (0..16).map(|i| i - 8).collect();
    let before = secret_host_copies("download_host");
    let held = cast_dev(&eng, &a, TY_FP8, 12);
    assert_eq!(secret_host_copies("download_host"), before, "holding on the device copies nothing");
    let (w, c) = held.download_host(&eng).unwrap();
    assert_eq!(secret_host_copies("download_host"), before + 1, "control: a download is counted");
    assert!(w.len() >= a.len() && c.len() == a.len());
}

/// The held entry point of the private-safe form (item L4): the gate, the codes, the fixed refusal texts,
/// the scrub at free and the device-to-host ledger. The library download is open-only; the tests read back.
mod private_form {
    use super::*;
    use zkml_verifier::profile::Profile;

    const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];

    fn view(eng: &Eng, xs: &[u64]) -> (crate::gpu1to1::ak3::ScrubBuf, DevView<B>) {
        let sb = eng.upload(xs).expect("upload");
        let v = DevView::<B>::from_raw(sb.ptr() as usize, xs.len(), Class::Persist);
        (sb, v)
    }

    /// T1: the held entry point under each private profile gives the reference codes (D1's quantize_ref).
    #[test]
    fn the_held_entry_gives_the_reference_codes_under_every_private_profile() {
        let eng = Eng::new().expect("engine");
        for p in PRIVATE {
            for (ty, f, wf) in [(TY_FP8, 10u32, 0u32), (TY_FP8, 24, 3), (TY_FP8, 53, 0), (TY_BF16, 12, 0), (TY_BF16, 40, 2)] {
                check_in(&eng, small_vals(0x51 + f as u64, 300), wf, ty, f, Some(p));
            }
            let mut e = Vec::new();
            fp8_edges(24, &mut e);
            check_in(&eng, e, 0, TY_FP8, 24, Some(p));
        }
    }

    /// T2: without the 2 LIFTED rows a private profile is refused by name (1 text); the open profile runs.
    #[test]
    fn the_held_entry_needs_both_lifted_rows_under_a_private_profile() {
        let eng = Eng::new().expect("engine");
        let (_sb, x) = view(&eng, &x_words(&[1, -2, 3, 4], 0));
        let one = [("ZKML_WITDEV", "test", "sigs")];
        let hold = [("ZKML_WITDEV_HOLD", "test", "sigs")];
        let empty_sha = [("ZKML_WITDEV", "", "sigs"), ("ZKML_WITDEV_HOLD", "test", "sigs")];
        let tables: [&[(&str, &str, &str)]; 4] = [&[], &one, &hold, &empty_sha];
        let mut refused = 0;
        for p in PRIVATE {
            for t in tables {
                let e = site_held_at(p, t, &eng, &x, TY_FP8, 0, 12, None, None).err().expect("refused");
                assert!(matches!(e, WitErr::Shape(REFUSED_HELD)), "{p:?} {t:?}: {e:?}");
                refused += 1;
            }
            assert!(site_held_at(p, &HELD_ROWS, &eng, &x, TY_FP8, 0, 12, None, None).is_ok(), "{p:?}: both rows lift it");
        }
        assert_eq!(refused, 12, "every private profile and table was checked");
        // control: the open profile runs with an empty table (the gate is the profile, not the table)
        assert!(site_held_at(Profile::Open, &[], &eng, &x, TY_FP8, 0, 12, None, None).is_ok());
        // the old entry point stays open-only: a private profile still reaches it only by `site_held`
        let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
        assert!(matches!(site(&eng, &x, TY_FP8, 0, 12, None, None).err(), Some(WitErr::Shape(_))), "site() is open-only");
        // the real table: refused until both rows are in it (the switch-off tip), run once both are (the switch-on tip)
        let both = ["ZKML_WITDEV", "ZKML_WITDEV_HOLD"].iter().all(|n| crate::v4_route::LIFTED.iter().any(|r| r.0 == *n && !r.1.is_empty() && !r.2.is_empty()));
        assert_eq!(site_held(&eng, &x, TY_FP8, 0, 12, None, None).is_ok(), both, "the held entry follows the real LIFTED table");
    }

    /// R2' cap preserved on the held private entry point: `T_cap` (not 448) gates `NonSat`, and
    /// `refusal_text_at` emits `NAME_V_CAP` under private profiles and open alike.
    #[test]
    fn a_held_private_capped_bound_keeps_its_cap_and_refuses_above_it() {
        let eng = Eng::new().expect("engine");
        let f = 20u32;
        let cap = 112u64 << f;
        let c = cap as i64;
        let ok = pad(vec![0, 1, c, -c]);
        let bad = pad(vec![0, 1, c + 1]);
        let neg = pad(vec![0, -c - 1]);
        assert!(run_in(&eng, &ok, 0, TY_FP8, f, Some(cap), None, Some(Profile::PrivateWeights)).is_ok());
        for vals in [&bad, &neg] {
            let e = run_in(&eng, vals, 0, TY_FP8, f, Some(cap), None, Some(Profile::PrivateWeights))
                .err()
                .expect("above cap refused");
            assert!(matches!(e, WitErr::NonSat), "{e:?}");
            for p in [Profile::Open, Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
                assert_eq!(
                    refusal_text_at(p, &e, Some("attn.v"), 1, 0, true),
                    zkml_reduction::fasr_next::requant::NAME_V_CAP,
                    "capped NonSat must emit NAME_V_CAP under {p:?}"
                );
            }
        }
        // Positive control: the same values pass at the uncapped 448 bound on the held private entry.
        assert!(run_in(&eng, &bad, 0, TY_FP8, f, Some(448u64 << f), None, Some(Profile::PrivateWeights)).is_ok());
    }

    /// T2: under a private profile each refusal class has 1 text per profile, equal for 2 different bad values;
    /// the open texts differ for them (the control that the predicate can see a value).
    #[test]
    fn the_private_refusal_texts_are_fixed_and_hold_no_value() {
        let pairs = [(WitErr::Fiber(1), WitErr::Fiber(2)), (WitErr::Port(1), WitErr::Port(77)), (WitErr::Shape("a"), WitErr::Shape("b")), (WitErr::Operand(1), WitErr::Operand(9))];
        let site = Some("attn.k");
        for p in PRIVATE {
            for (a, b) in &pairs {
                let (ta, tb) = (refusal_text_at(p, a, site, 0x4, 3, false), refusal_text_at(p, b, site, 0x9, 11, false));
                assert_eq!(ta, tb, "{p:?}: the text depends on the value: {ta:?} against {tb:?}");
                assert!(ta.contains(p.name()), "the text names the profile: {ta}");
                for bad in ["0x", "bits", "elements", "kind", "/3", "/11"] {
                    assert!(!ta.contains(bad), "{p:?}: {bad} in {ta:?}");
                }
            }
            // the non-saturable refusal names the public site only (uncapped) or NAME_V_CAP (capped), equal for every value
            assert_eq!(refusal_text_at(p, &WitErr::NonSat, site, 1, 0, false), "cast value above the non-saturable bound at attn.k");
            assert_eq!(refusal_text_at(p, &WitErr::NonSat, site, 1, 0, true), zkml_reduction::fasr_next::requant::NAME_V_CAP);
        }
        assert_eq!(refusal_text_at(Profile::Open, &WitErr::NonSat, site, 1, 0, true), zkml_reduction::fasr_next::requant::NAME_V_CAP);
        assert_eq!(refusal_text_at(Profile::Open, &WitErr::NonSat, site, 1, 0, false), "cast value above the non-saturable bound at attn.k");
        for (a, b) in &pairs[..2] {
            let (oa, ob) = (refusal_text_at(Profile::Open, a, site, 0x4, 3, false), refusal_text_at(Profile::Open, b, site, 0x4, 3, false));
            assert_ne!(oa, ob, "control: the open text carries the value");
        }
        // control: a formatter that puts the bits in the private text fails the same equality
        let leaky = |b: u32| format!("ZKML_WITDEV: a cast value is in no fiber (bits {b:#x}, profile `private_weights`)");
        assert_ne!(leaky(1), leaky(2), "control");
    }

    /// T2: on the device, 2 different bad words end in 2 different open texts and in 1 private text.
    #[test]
    fn two_bad_words_give_one_private_text_on_the_device() {
        let eng = Eng::new().expect("engine");
        let mut noncanon = x_words(&[1, 2, 3, 4], 0);
        noncanon[2] = P; // a word that is not canonical: E_NONCANON
        let mut range = x_words(&[1, 2, 3, 4], 0);
        range[2] = (1u64 << 62) + 5; // |w| >= 2^62: E_RANGE
        // 1 and 3 port mismatches: an all-zero port against nonzero codes
        let nz1 = x_words(&[0, 0, 0, 0, 0, 0, 0, 1000], 0);
        let nz3 = x_words(&[0, 0, 0, 0, 0, 1000, 1000, 1000], 0);
        let zero_port = pack_port(std::iter::repeat(0u16).take(8));
        let mut texts = Vec::new();
        for (xs, port) in [(&noncanon, None), (&range, None), (&nz1, Some(&zero_port[..])), (&nz3, Some(&zero_port[..]))] {
            let (_sb, x) = view(&eng, xs);
            let e = site_held_at(Profile::PrivateWeights, &HELD_ROWS, &eng, &x, TY_FP8, 0, 12, None, port).err().expect("refused");
            texts.push((refusal_text_at(Profile::Open, &e, None, 1, 0, false), refusal_text_at(Profile::PrivateWeights, &e, None, 1, 0, false), e));
        }
        assert!(matches!(texts[0].2, WitErr::Fiber(1)) && matches!(texts[1].2, WitErr::Fiber(2)), "bits 1 and 2: {:?} {:?}", texts[0].2, texts[1].2);
        assert!(matches!(texts[2].2, WitErr::Port(1)) && matches!(texts[3].2, WitErr::Port(3)), "counts 1 and 3: {:?} {:?}", texts[2].2, texts[3].2);
        assert_ne!(texts[0].0, texts[1].0, "control: the open texts differ");
        assert_ne!(texts[2].0, texts[3].0, "control: the open texts differ");
        assert_eq!(texts[0].1, texts[1].1, "private text of the 2 fiber words");
        assert_eq!(texts[2].1, texts[3].1, "private text of the 2 port counts");
    }

    /// The library download is open-only: a private profile is refused by name and nothing is counted.
    #[test]
    fn download_host_is_refused_under_a_private_profile_and_runs_open() {
        let eng = Eng::new().expect("engine");
        let (_sb, x) = view(&eng, &x_words(&[5, -6, 7, 8], 0));
        let dw = site_held_at(Profile::Open, &[], &eng, &x, TY_FP8, 0, 12, None, None).expect("site");
        let before = secret_host_copies("download_host");
        {
            let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
            let e = dw.download_host(&eng).err().expect("refused");
            assert!(format!("{e:?}").contains("open privacy profile only"), "{e:?}");
        }
        assert_eq!(secret_host_copies("download_host"), before, "a refused download copies and counts nothing");
        assert!(dw.download_host(&eng).is_ok(), "control: the open profile downloads");
        assert_eq!(secret_host_copies("download_host"), before + 1);
    }

    /// T3: scrub at free of the held path: `site_held_at`, `stash_cast`, a refusal at the 4th site, `forget_epoch`.
    /// Every freed block reads zero; with the scrub skipped the probe sees the data (the canary).
    #[cfg(feature = "field_k3")]
    #[test]
    fn the_held_path_and_its_abort_zero_every_engine_block_and_the_canary_fails() {
        use crate::gpu1to1::ak3::scrub_test;
        use crate::gpu1to1::ak3_mem::pool_iso;
        let _s = stash_guard();
        let n = 1024usize;
        for skip in [false, true] {
            let _g = pool_iso::hooks();
            let eng = Eng::new().expect("engine");
            let xs = x_words(&small_vals(0xC0FFEE, n).iter().map(|v| v + 1500).collect::<Vec<_>>(), 0);
            let (_sb, x) = view(&eng, &xs);
            let mut bad = xs.clone();
            bad[5] = P;
            let (_sb2, xbad) = view(&eng, &bad);
            scrub_test::start(skip);
            let epoch = next_epoch();
            for i in 0..3u16 {
                let dw = site_held_at(Profile::PrivateWeights, &HELD_ROWS, &eng, &x, TY_FP8, 0, 12, None, None).expect("site");
                stash_cast((7, 1, i), epoch, dw);
            }
            assert_eq!(cast_stash_len(), 3);
            let e = site_held_at(Profile::PrivateWeights, &HELD_ROWS, &eng, &xbad, TY_FP8, 0, 12, None, None).err().expect("refused");
            assert!(matches!(e, WitErr::Fiber(1)), "{e:?}");
            forget_epoch(7, epoch);
            assert_eq!(cast_stash_len(), 0, "the layer state takes its entries");
            eng.flush_scrubs();
            let (blocks, bytes, nz) = scrub_test::stop();
            let sizes = scrub_test::sizes();
            assert!(blocks >= 8, "skip {skip}: the probe saw the freed blocks: {blocks}");
            assert!(bytes >= 8 * n as u64 * 3, "skip {skip}: bytes {bytes}");
            let w_nz = sizes.iter().filter(|(words, nzw)| *words == n as u64 && *nzw == 1).count();
            if skip {
                assert!(nz > 0 && w_nz >= 3, "canary: with the scrub off the probe must see the witness words: nz {nz} w {w_nz}");
            } else {
                assert_eq!((nz, w_nz), (0, 0), "a block was freed non-zero after the held path or its abort: {sizes:?}");
            }
            println!("WITDEV_SCRUB skip {skip}: blocks {blocks} bytes {bytes} nonzero {nz} w_nonzero {w_nz}");
        }
    }

    /// The D2H ledger of the held path by call site, in the form of A1's `wx_held_zero_secret_d2h_private`.
    #[cfg(feature = "field_k3")]
    type SiteKey = (String, u32, u64);
    #[cfg(feature = "field_k3")]
    #[derive(Clone, PartialEq, Debug)]
    struct Ledger {
        all: std::collections::BTreeMap<SiteKey, u64>,
        secret: std::collections::BTreeMap<(String, u32), u64>,
    }

    #[cfg(feature = "field_k3")]
    fn ledger_now() -> Ledger {
        Ledger {
            all: crate::gpu1to1::ak3_mem::d2h_sites().into_iter().map(|((f, l, b), n)| ((f.to_string(), l, b), n)).collect(),
            secret: crate::gpu1to1::ak3_mem::secret_sites().into_iter().map(|((f, l), n)| ((f.to_string(), l), n)).collect(),
        }
    }

    #[cfg(feature = "field_k3")]
    fn delta(a: &Ledger, b: &Ledger) -> Ledger {
        Ledger {
            all: b.all.iter().filter_map(|(k, v)| { let d = v - a.all.get(k).copied().unwrap_or(0); (d > 0).then(|| (k.clone(), d)) }).collect(),
            secret: b.secret.iter().filter_map(|(k, v)| { let d = v - a.secret.get(k).copied().unwrap_or(0); (d > 0).then(|| (k.clone(), d)) }).collect(),
        }
    }

    /// The Secret copies equal the named sites and every site of the ledger is a named one.
    #[cfg(feature = "field_k3")]
    fn named(got: &Ledger, want: &Ledger) -> Result<(), String> {
        if got.secret != want.secret {
            return Err(format!("unnamed Secret host copy: {:?} != named {:?}", got.secret, want.secret));
        }
        if let Some(k) = got.all.keys().find(|k| !want.all.contains_key(*k)) {
            return Err(format!("unnamed D2H site: {}:{} {} B", k.0, k.1, k.2));
        }
        if got.all != want.all {
            return Err(format!("unnamed public host copy: ledger {:?} != named {:?}", got.all, want.all));
        }
        Ok(())
    }

    /// The line of `witdev.rs` that ends with the marker `// D2H-SITE witdev_err`: exactly 1.
    #[cfg(feature = "field_k3")]
    fn err_site_line() -> u32 {
        let hits: Vec<usize> = include_str!("../witdev.rs").lines().enumerate().filter(|(_, l)| l.trim_end().ends_with("// D2H-SITE witdev_err")).map(|(i, _)| i + 1).collect();
        assert_eq!(hits.len(), 1, "the D2H-SITE marker of the refusal word: {} lines", hits.len());
        hits[0] as u32
    }

    /// T4: the held form copies to the host only the refusal word (8 B per site, Secret class); `download_host`
    /// under a private profile copies nothing; a planted download of `w` is seen and named.
    #[cfg(feature = "field_k3")]
    #[test]
    fn the_held_form_copies_only_the_refusal_word_and_a_planted_copy_is_seen() {
        use crate::gpu1to1::ak3_mem::pool_iso;
        let _g = pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let xs = x_words(&small_vals(3, 256), 0);
        let (_sb, x) = view(&eng, &xs);
        let f = "src/gpu1to1/witdev.rs".to_string();
        let line = err_site_line();
        let want = Ledger { all: [((f.clone(), line, 8u64), 3u64)].into_iter().collect(), secret: [((f.clone(), line), 3u64)].into_iter().collect() };
        let s0 = ledger_now();
        let held: Vec<DevCastWitness> = (0..3).map(|_| site_held_at(Profile::PrivateWeights, &HELD_ROWS, &eng, &x, TY_FP8, 0, 12, None, None).expect("site")).collect();
        let got = delta(&s0, &ledger_now());
        eprintln!("WITDEV_D2H_LEDGER {got:?}");
        assert!(!got.all.is_empty() && !got.secret.is_empty(), "the probe counted nothing: it checks nothing");
        named(&got, &want).expect("the held sites copy only the named refusal word");
        // a refused download copies nothing
        {
            let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
            let t = ledger_now();
            assert!(held[0].download_host(&eng).is_err());
            assert_eq!(delta(&t, &ledger_now()), Ledger { all: Default::default(), secret: Default::default() }, "a refused download adds no copy");
        }
        // control (a): a planted download of w is an unnamed Secret copy
        let t = ledger_now();
        let _ = held[0].w.download_on(eng.stream()).expect("planted");
        let e = named(&delta(&s0, &ledger_now()), &want).expect_err("a planted Secret copy must fail");
        assert!(e.contains("unnamed Secret host copy"), "{e}");
        let _ = t;
        // control (b): one more copy at the named site is a count change
        let mut g = got.clone();
        *g.all.get_mut(&(f.clone(), line, 8)).unwrap() += 1;
        assert!(named(&g, &want).is_err(), "a changed count at the named site must fail");
    }
}

// B1 (review_w5_mempool_2f44c507): the stream-0 to compute-stream order of the witdev readers. A slow stream-0
// producer is the only writer of the resident tensor; the reader runs on the non-blocking compute stream of `Eng`.
// Guard: `eng.stream().wait_main()` at site_body, b1_site and b1_operand_check (event wait, no host sync).
// Built on the production FFI only (no test kernel), so it runs at GF(p^2) (gk_test exe) and at field_k3.
pub(crate) mod stream0 {
    use crate::gpu1to1::k2_ffi as ffi;
    use std::ffi::c_void;
    use std::ptr::null_mut;

    /// Scratch the producer clears before its write: 120 memsets of 2 GiB queue about 100 ms on stream 0.
    const SCRATCH_BYTES: usize = 2 << 30;
    const REPS: usize = 120;

    /// A device block that only stream 0 writes, behind a long memset backlog. Nothing syncs stream 0 after
    /// the launch; drop syncs stream 0 and frees everything.
    pub(crate) struct SlowBlock {
        dst: *mut c_void,
        scratch: *mut c_void,
        pin: *mut c_void,
        bytes: usize,
        pub(crate) n: usize,
    }

    impl SlowBlock {
        pub(crate) fn launch(words: &[u64]) -> SlowBlock {
            let bytes = words.len() * 8;
            let (mut dst, mut scratch, mut pin) = (null_mut(), null_mut(), null_mut());
            // SAFETY: out pointers are valid; sizes match the allocations; every call is on stream 0 (null).
            unsafe {
                assert_eq!(ffi::zkml_1to1_k2_malloc(&mut dst, bytes), 0, "dst");
                assert_eq!(ffi::zkml_1to1_k2_malloc(&mut scratch, SCRATCH_BYTES), 0, "scratch");
                assert_eq!(ffi::zkml_1to1_k2_host_alloc(&mut pin, bytes), 0, "pinned source");
                std::ptr::copy_nonoverlapping(words.as_ptr(), pin as *mut u64, words.len());
                assert_eq!(ffi::zkml_1to1_k2_memset(dst, 0, bytes, null_mut()), 0, "clear dst");
                for i in 0..REPS {
                    assert_eq!(ffi::zkml_1to1_k2_memset_async(scratch, (i & 0x7f) as i32, SCRATCH_BYTES, null_mut()), 0);
                }
                // Async H2D from pinned memory: the real write of dst, queued behind the backlog.
                assert_eq!(ffi::zkml_1to1_k2_copy_async(dst, pin, bytes, 1, null_mut()), 0, "slow write");
            }
            SlowBlock { dst, scratch, pin, bytes, n: words.len() }
        }

        pub(crate) fn ptr(&self) -> *const u64 {
            self.dst as *const u64
        }
    }

    impl Drop for SlowBlock {
        fn drop(&mut self) {
            // SAFETY: stream 0 drains first; each pointer was allocated in `launch` and is freed once.
            unsafe {
                let _ = ffi::zkml_1to1_k2_sync(null_mut());
                let _ = ffi::zkml_1to1_k2_free(self.dst);
                let _ = ffi::zkml_1to1_k2_free(self.scratch);
                let _ = ffi::zkml_1to1_k2_host_free(self.pin, self.bytes);
            }
        }
    }
}

mod stream0_order {
    use super::stream0::SlowBlock;
    use super::*;

    fn view(b: &SlowBlock) -> DevView<B> {
        DevView::<B>::from_raw(b.ptr() as usize, b.n, Class::Persist)
    }

    /// Canary: an engine-stream read with no stream-0 wait sees the old (zero) words. If this ever reads the
    /// data, the slow producer no longer opens the hazard and the controls below prove nothing.
    #[test]
    fn the_slow_stream0_producer_opens_the_hazard() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let src: Vec<u64> = (0..256u64).map(|i| 1000 + i).collect();
        drop(eng.copy_dev(SlowBlock::launch(&src).ptr(), src.len()).expect("warm"));
        let mut stale = 0;
        for _ in 0..3 {
            let p = SlowBlock::launch(&src);
            let got = eng.copy_dev(p.ptr(), src.len()).expect("copy").download_on(eng.stream()).expect("download");
            stale += (got[..src.len()] != src[..]) as u32;
        }
        assert!(stale > 0, "canary: an engine-stream read with no stream-0 wait must see stale words ({stale}/3)");
    }

    /// site_body: the words and the codes of a slow stream-0 `x` equal the reference.
    #[test]
    fn site_orders_after_a_slow_stream0_producer() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let both: Vec<i64> = small_vals(31, 64).iter().flat_map(|&v| [v, -v]).collect();
        let vals = pad(both);
        let xs = x_words(&vals, 0);
        // Plain runs first: the engine pool holds its blocks, so no allocation sits between the launches.
        check(&eng, small_vals(5, 64), 0, TY_FP8, 14);
        drop(site(&eng, &view(&SlowBlock::launch(&xs)), TY_FP8, 0, 14, None, None).expect("warm"));
        for t in 0..3 {
            let p = SlowBlock::launch(&xs);
            let dw = site(&eng, &view(&p), TY_FP8, 0, 14, None, None).unwrap_or_else(|e| panic!("trial {t}: {e:?}"));
            let (w, c) = dw.download_host(&eng).expect("download");
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(w[i], field(v), "trial {t}: w[{i}] v {v}: the witdev read ran before the stream-0 producer");
                let r = quantize_ref(CastSpec::OCP448, v as i128, 14) as u32;
                assert_eq!(c[i], r, "trial {t}: code[{i}]");
            }
        }
    }

    /// b1_site: the cells of a slow stream-0 `mlp.h` are the signed lift.
    #[test]
    fn b1_site_orders_after_a_slow_stream0_producer() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let (n_c, n_b) = (3u32, 4u32);
        let n = 1usize << (n_c + n_b);
        let _warm = b1_dev(&eng, &b1_input(n, 3), n_c, n_b);
        for t in 0..3 {
            let vals = b1_input(n, 90 + t);
            let xs: Vec<u64> = vals.iter().map(|&v| field(v)).collect();
            let p = SlowBlock::launch(&xs);
            let d = b1_site(&eng, &view(&p), 0, n_c, n_b).unwrap_or_else(|e| panic!("trial {t}: {e:?}"));
            let c = d.cells.download_on(eng.stream()).expect("cells");
            for i in 0..n {
                assert_eq!(c[i] as i64, vals[i], "trial {t}: cell {i}: the b1_site read ran before the stream-0 producer");
            }
        }
    }

    /// b1_operand_check: a slow stream-0 `mlp.h_op` equal to the port value is accepted.
    #[test]
    fn b1_operand_check_orders_after_a_slow_stream0_producer() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let (n_c, n_b) = (3u32, 4u32);
        let n = 1usize << (n_c + n_b);
        let nb = 1usize << n_b;
        let vals = b1_input(n, 77);
        let d = b1_dev(&eng, &vals, n_c, n_b);
        let fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap(), nb);
        let half = (P as u128 + 1) / 2;
        let mut inv_f = 1u128;
        for _ in 0..d.cols.f {
            inv_f = inv_f * half % P as u128;
        }
        let hop: Vec<u64> = (0..n)
            .map(|x| {
                let f = fb[x >> n_c];
                let code = quantize_ref(CastSpec::OCP448, vals[x] as i128, f) as u32;
                let mag = ((zkml_reduction::cast_exact_ref::mag10((code & 127) as u8) as i128) << (f - 10)) as u128;
                let vf = if mag == 0 { 0 } else if code & 128 != 0 { P as u128 - mag } else { mag };
                (vf * inv_f % P as u128) as u64
            })
            .collect();
        b1_operand_check(&eng, &d, &view(&SlowBlock::launch(&hop)), inv_f as u64).expect("warm run");
        for t in 0..3 {
            let p = SlowBlock::launch(&hop);
            let r = b1_operand_check(&eng, &d, &view(&p), inv_f as u64);
            assert!(r.is_ok(), "trial {t}: {r:?}: the b1_operand_check read ran before the stream-0 producer");
        }
    }

    /// P2-1: hoisted `wait_main` across a held witness batch (`site_held_queued_buf`):
    /// when all stream-0 producers are queued before site 0 (`wait_main = true`),
    /// site 1 (`wait_main = false`) reads exact reference; failing positive control
    /// queues a new slow stream-0 producer between site 0 and site 1 and proves
    /// `wait_main = false` sees stale reads while `wait_main = true` reads exact.
    #[test]
    fn hoisted_wait_main_orders_batch_and_mid_slot_control_catches_missing_wait() {
        let _g = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let eng = Eng::new().expect("engine");
        let both0: Vec<i64> = small_vals(41, 64).iter().flat_map(|&v| [v, -v]).collect();
        let both1: Vec<i64> = small_vals(53, 64).iter().flat_map(|&v| [v, -v]).collect();
        let vals0 = pad(both0);
        let vals1 = pad(both1);
        let xs0 = x_words(&vals0, 0);
        let xs1 = x_words(&vals1, 0);
        check(&eng, small_vals(5, 64), 0, TY_FP8, 14);
        let mut errs = eng.zeroed(2).expect("errs");
        let ep0 = errs.ptr_mut() as *mut u32;
        // SAFETY: `errs` holds 2 u64s = 4 u32s; slot 1 sits at +2 u32s.
        let ep1 = unsafe { ep0.add(2) };
        drop(
            site_held_queued_buf(&eng, &view(&SlowBlock::launch(&xs0)), TY_FP8, 0, 14, None, None, ep0, true)
                .expect("warm"),
        );

        // 1. Honest hoisted batch: both stream-0 producers queued before site 0 (`wait_main = true`).
        for t in 0..3 {
            let p0 = SlowBlock::launch(&xs0);
            let p1 = SlowBlock::launch(&xs1);
            let d0 = site_held_queued_buf(&eng, &view(&p0), TY_FP8, 0, 14, None, None, ep0, true)
                .unwrap_or_else(|e| panic!("trial {t} d0: {e:?}"));
            let d1 = site_held_queued_buf(&eng, &view(&p1), TY_FP8, 0, 14, None, None, ep1, false)
                .unwrap_or_else(|e| panic!("trial {t} d1: {e:?}"));
            let (w0, c0) = d0.download_host(&eng).expect("dl0");
            let (w1, c1) = d1.download_host(&eng).expect("dl1");
            for (i, &v) in vals0.iter().enumerate() {
                assert_eq!(w0[i], field(v), "honest hoisted trial {t} site0 w[{i}]");
                assert_eq!(c0[i], quantize_ref(CastSpec::OCP448, v as i128, 14) as u32);
            }
            for (i, &v) in vals1.iter().enumerate() {
                assert_eq!(w1[i], field(v), "honest hoisted trial {t} site1 w[{i}]");
                assert_eq!(c1[i], quantize_ref(CastSpec::OCP448, v as i128, 14) as u32);
            }
        }

        // 2. Failing positive control: a new slow stream-0 producer queued AFTER site 0
        //    and BEFORE site 1 causes stale reads under `wait_main = false`, while
        //    `wait_main = true` waits on the new producer and reads exact reference.
        let mut stale = 0u32;
        for _ in 0..4 {
            let p0 = SlowBlock::launch(&xs0);
            let d0 = site_held_queued_buf(&eng, &view(&p0), TY_FP8, 0, 14, None, None, ep0, true).expect("d0");
            let _ = d0.download_host(&eng).expect("drain site 0");
            let p_mid = SlowBlock::launch(&xs1);
            let d1_nowait = site_held_queued_buf(&eng, &view(&p_mid), TY_FP8, 0, 14, None, None, ep1, false).expect("d1");
            let (w1, _) = d1_nowait.download_host(&eng).expect("dl mid nowait");
            let want: Vec<u64> = vals1.iter().map(|&v| field(v)).collect();
            if w1[..want.len()] != want[..] {
                stale += 1;
            }
            // Same mid-slot producer with `wait_main = true` reads exact reference.
            let p_mid_ok = SlowBlock::launch(&xs1);
            let d1_wait = site_held_queued_buf(&eng, &view(&p_mid_ok), TY_FP8, 0, 14, None, None, ep1, true).expect("d1 wait");
            let (w1_ok, c1_ok) = d1_wait.download_host(&eng).expect("dl mid wait");
            assert_eq!(&w1_ok[..want.len()], &want[..], "wait_main=true must wait for mid-slot producer");
            for (i, &v) in vals1.iter().enumerate() {
                assert_eq!(c1_ok[i], quantize_ref(CastSpec::OCP448, v as i128, 14) as u32);
            }
        }
        assert!(stale > 0, "control: mid-slot stream-0 launch with wait_main=false must observe stale reads ({stale}/4)");
        eprintln!("WITDEV_HOISTED_WAIT_MAIN_PASS stale_control={stale}/4");
    }
}
