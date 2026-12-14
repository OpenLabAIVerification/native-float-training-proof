//! Byte gate: the streamed FT against `dev_ft_by` (AK3, today's FT path) on
//! batches with the leaf sources of the k = 3 layer prover.
//! `E1FT_SET`: `small` (default), `4096` (the 1x4096x1 batch shapes), `y3`
//! (long W points, 1,024 trees), `big` (depth 26) or `all` (small + 4096).

use crate::gpu1to1::ak3::{E3, Eng, ONE, ScrubBuf, ZERO};
use crate::gpu1to1::ak3_layer::{at, dev_ft_by, of_c, to_c};
use crate::gpu1to1::e1_ft::*;
use zkml_reduction::fasr_next::field::ChallengeField;
use zkml_reduction::fasr_next::fs::{FsChain, Tag};
use zkml_reduction::fasr_next::ft::FtBatchProof;
use zkml_reduction::fasr_next::range;
use ark_ff::{Field, One, Zero};
use zkml_reduction::fasr_next::field::gl3::Gl3;
use zkml_reduction::fasr_next::fs::Blake3Chain;

type C3 = Gl3;

// INJECT_EVENT and LAST_STATS are process globals: 1 e1ft test at a time.
static E1_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
pub(super) fn e1_lock() -> std::sync::MutexGuard<'static, ()> {
    E1_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
const P: u64 = 0xFFFF_FFFF_0000_0001;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn e(&mut self) -> E3 {
        [self.next() % P, self.next() % P, self.next() % P]
    }
}

#[derive(Clone, Copy, Debug)]
enum K {
    R(u32),
    W1,
    W2,
    /// W2 with points `k` coordinates longer than the depth (fit_point).
    WL(usize),
    Y,
    T,
}

/// Device data of 1 tree, as the layer prover holds it.
enum Src {
    R { a: E3, col: ScrubBuf },
    W { gamma: E3, col: ScrubBuf, pts: Vec<(E3, Vec<E3>)>, two: bool },
    Y { gamma: E3, y: crate::gpu1to1::ak3::Tab },
    T { gamma: E3, mu: E3, m: ScrubBuf, rt: u32, widths: Vec<u32> },
}

fn make(eng: &Eng, k: K, d: usize, g: &mut Rng) -> Src {
    let n = 1usize << d;
    match k {
        K::R(b) => {
            let col: Vec<u64> = (0..n).map(|_| g.next() & ((1u64 << b) - 1)).collect();
            Src::R { a: g.e(), col: eng.upload(&col).expect("col") }
        }
        K::W1 | K::W2 | K::WL(_) => {
            let np = if matches!(k, K::W1) { 1 } else { 2 };
            let len = d + if let K::WL(x) = k { x } else { 0 };
            let pts = (0..np).map(|_| (g.e(), (0..len).map(|_| g.e()).collect())).collect();
            let col: Vec<u64> = (0..n).map(|_| g.next() & 0xFFFF).collect();
            Src::W { gamma: g.e(), col: eng.upload(&col).expect("col"), pts, two: np == 2 }
        }
        K::Y => {
            let v: Vec<E3> = (0..n).map(|_| g.e()).collect();
            Src::Y { gamma: g.e(), y: eng.upload_tab(&v).expect("y") }
        }
        K::T => {
            let rt = (d - 1) as u32;
            let mut widths: Vec<u32> = vec![rt - 1, rt / 2, 8.min(rt - 2), 3];
            widths.sort_unstable_by(|a, b| b.cmp(a));
            widths.dedup();
            let m: Vec<u64> = (0..n).map(|_| g.next() % P).collect();
            Src::T { gamma: g.e(), mu: g.e(), m: eng.upload(&m).expect("m"), rt, widths }
        }
    }
}

fn leaf(s: &Src, d: usize) -> Leaf {
    match s {
        Src::R { a, col } => Leaf::R { c: *a, col: col.ptr() },
        Src::W { gamma, col, pts, .. } => Leaf::W {
            gamma: *gamma,
            col: col.ptr(),
            pts: pts
                .iter()
                .map(|(b, r)| {
                    let rc: Vec<C3> = r.iter().map(|&e| to_c::<C3>(e).expect("coords")).collect();
                    fit_point(to_c::<C3>(*b).expect("coords"), &rc, d).expect("point at least depth long")
                })
                .collect(),
        },
        Src::Y { gamma, y } => Leaf::Y { gamma: *gamma, p: y.ptr() },
        Src::T { gamma, mu, m, rt, widths } => {
            Leaf::T { gamma: *gamma, mu: *mu, m: m.ptr(), rt: *rt, widths: widths.clone() }
        }
    }
}

/// The fill of `ak3_layer` for each tree kind (prologue R; CodeWit = W2 with
/// eq tables; ExpWit = W1 eq in place; ExpTab = Y; RangeTab = T).
fn fill_tree(eng: &Eng, s: &Src, n: usize, pp: *mut u64, qp: *mut u64) {
    let neg1 = of_c(-C3::one());
    match s {
        Src::R { a, col } => {
            eng.affine_into(ONE, ZERO, None, ZERO, None, n, pp).expect("p");
            eng.affine_into(*a, neg1, Some(col), ZERO, None, n, qp).expect("q");
        }
        Src::W { gamma, col, pts, two } => {
            if *two {
                let e1 = eng.eq(&pts[0].1).expect("e1");
                let e2 = eng.eq(&pts[1].1).expect("e2");
                eng.lincomb_into(&[(e1.ptr(), pts[0].0), (e2.ptr(), pts[1].0)], n, pp).expect("p");
            } else {
                eng.eq_into(&pts[0].1, pp).expect("eq w");
                eng.lincomb_into(&[(pp as *const u64, pts[0].0)], n, pp).expect("beta eq");
            }
            eng.affine_into(*gamma, neg1, Some(col), ZERO, None, n, qp).expect("q");
        }
        Src::Y { gamma, y } => {
            eng.lincomb_into(&[(y.ptr(), ONE)], n, pp).expect("Y copy");
            eng.affine_into(*gamma, neg1, None, ZERO, None, n, qp).expect("q");
        }
        Src::T { gamma, mu, m, rt, widths } => {
            eng.lift_into(m, n, pp).expect("p");
            let tab = range::table_entries(*rt, widths);
            let tv = eng.upload(&tab.iter().map(|e| e.0).collect::<Vec<_>>()).expect("tv");
            let tb = eng.upload(&tab.iter().map(|e| u64::from(e.1)).collect::<Vec<_>>()).expect("tb");
            let s2 = of_c(-to_c::<C3>(*mu).expect("coords"));
            eng.affine_into(*gamma, neg1, Some(&tv), s2, Some(&tb), n, qp).expect("q");
        }
    }
}

fn chain() -> Blake3Chain {
    Blake3Chain::new(b"fasr-e1ft-test", 0, C3::FIELD_ID, &[7u8; 32])
}

/// 1 case: dev_ft_by on a recording chain, the streamed FT on its replay.
/// `bad` plants a leaf fault in the streamed side only (negative control).
fn case(eng: &Eng, name: &str, d: usize, ks: &[K], seed: u64, ls: i32, flags: i32, lie: bool, bad: bool) -> bool {
    let mut g = Rng(seed);
    let srcs: Vec<Src> = ks.iter().map(|&k| make(eng, k, d, &mut g)).collect();
    let mut leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    if bad {
        if let Leaf::R { c, .. } | Leaf::W { gamma: c, .. } | Leaf::Y { gamma: c, .. } | Leaf::T { gamma: c, .. } =
            leaves.last_mut().expect("a tree")
        {
            c[1] = (c[1] + 1) % P;
        }
    }
    let n = 1usize << d;
    let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
        fill_tree(eng, &srcs[t], n, pp, qp);
        Ok(())
    };
    let lie = lie.then(|| (0usize, [to_c::<C3>(g.e()).expect("coords"), C3::one()]));
    let mut base = chain();
    let t0 = std::time::Instant::now();
    let mut rec = Rec { inner: &mut base, ev: Vec::new() };
    let (pa, za) = dev_ft_by(eng, ks.len(), d, &mut fill, lie, &mut rec).expect("dev_ft_by");
    let ta = t0.elapsed().as_secs_f64();
    let mut rp = Replay { ev: rec.ev, ..Default::default() };
    let t1 = std::time::Instant::now();
    let got = dev_ft_stream::<C3, _>(eng, d, &leaves, lie, ls, flags, &mut rp).expect("dev_ft_stream");
    let tb = t1.elapsed().as_secs_f64();
    let (pb, zb, s) = match got {
        Ok(v) => v,
        Err((rc, _, _)) => {
            println!("E1FT_GATE case={name} rc={rc} FAIL");
            return false;
        }
    };
    let (ba, bb) = (proof_bytes(&pa, &za), proof_bytes(&pb, &zb));
    let ok = ba == bb && rp.first_bad.is_none() && rp.pos == rp.ev.len();
    let mut h = Blake3Chain::new(b"e1ft-proof-digest", 0, 0, &[0u8; 32]);
    h.absorb(Tag::new(b"p"), &ba);
    println!(
        "E1FT_GATE case={name} {} depth={d} nt={} ls={ls} flags={flags} lie={} events={} proof_B={} proof_digest={} \
         ak3_s={ta:.3} e1_s={tb:.3} ft_alloc_peak_B={} build_end_live_B={} aux_B={} used_peak_B={} {}",
        if ok { "EQUAL" } else { "DIFF" },
        ks.len(),
        lie.is_some(),
        rp.ev.len(),
        ba.len(),
        hex8(&h.digest()),
        s.ft_alloc_peak_b,
        s.build_end_live_b,
        s.aux_b,
        s.used_peak_b,
        build_tag()
    );
    ok
}

fn rep(k: K, m: usize) -> Vec<K> {
    vec![k; m]
}

fn cat(parts: &[Vec<K>]) -> Vec<K> {
    parts.concat()
}

/// (name, depth, kinds). The 4096 set: the batches of the C3 1x4096x1 row
/// (nt and depth from its AK3-MEM lines); kinds per tree from the statement.
fn cases(set: &str) -> Vec<(String, usize, Vec<K>)> {
    let mut v: Vec<(String, usize, Vec<K>)> = Vec::new();
    if set == "small" || set == "all" {
        v.push(("s_r6".into(), 6, rep(K::R(5), 3)));
        v.push(("s_r9".into(), 9, cat(&[rep(K::R(8), 2), rep(K::R(1), 1), rep(K::R(24), 2)])));
        v.push(("s_w1y8".into(), 8, cat(&[rep(K::W1, 2), rep(K::Y, 1)])));
        v.push(("s_w2w1_10".into(), 10, cat(&[rep(K::W2, 3), rep(K::W1, 2)])));
        v.push(("s_yt12".into(), 12, vec![K::Y, K::T]));
        v.push(("s_mix13".into(), 13, cat(&[rep(K::W2, 2), rep(K::W1, 4), rep(K::Y, 2), rep(K::T, 1)])));
        v.push(("s_r16x40".into(), 16, rep(K::R(16), 40)));
        v.push(("s_w16x9".into(), 16, cat(&[rep(K::W1, 6), rep(K::W2, 3)])));
    }
    if set == "4096" || set == "all" {
        v.push(("p_d18_r608".into(), 18, rep(K::R(24), 608)));
        v.push(("p_d23_r7".into(), 23, rep(K::R(24), 7)));
        v.push(("e_d18_w2x48_w1x64".into(), 18, cat(&[rep(K::W2, 48), rep(K::W1, 64)])));
        v.push(("e_d19_w1x64_y".into(), 19, cat(&[rep(K::W1, 64), rep(K::Y, 1)])));
        v.push(("e_d21_w1x64".into(), 21, rep(K::W1, 64)));
        v.push(("e_d23_w2_w1x64".into(), 23, cat(&[rep(K::W2, 1), rep(K::W1, 64)])));
        v.push(("e_d25_y_t".into(), 25, vec![K::Y, K::T]));
    }
    if set == "y3" {
        v.push(("y3_fit_d10_k1".into(), 10, vec![K::WL(1), K::WL(1)]));
        v.push(("y3_fit_d12_k3".into(), 12, vec![K::WL(3), K::W1, K::WL(2)]));
        v.push(("y3_t1024_r_d12".into(), 12, rep(K::R(24), 1024)));
        v.push(("y3_t1024_mix_d10".into(), 10, cat(&[rep(K::W2, 300), rep(K::W1, 699), rep(K::Y, 24), vec![K::T]])));
    }
    if set == "big" {
        v.push(("y3_d26_r2".into(), 26, rep(K::R(24), 2)));
        v.push(("y3_d26_w2_w1".into(), 26, vec![K::W2, K::W1]));
        v.push(("y3_d26_y_t".into(), 26, vec![K::Y, K::T]));
    }
    v
}

fn gate_set() -> String {
    std::env::var("E1FT_SET").unwrap_or_else(|_| "small".into())
}

#[test]
fn e1ft_byte_gate_vs_ak3() {
    let _g = e1_lock();
    let eng = Eng::new().expect("engine");
    let set = gate_set();
    let mut fails = Vec::new();
    for (i, (name, d, ks)) in cases(&set).into_iter().enumerate() {
        let seed = 0xE1F7_0000 + i as u64;
        if !case(&eng, &name, d, &ks, seed, LS, 0, false, false) {
            fails.push(name.clone());
        }
        // Extra paths on the small set: lie root, forced h(1) pass, LS 3.
        if set != "4096" && d <= 16 {
            for (tag, ls, fl, lie) in [("lie", LS, 0, true), ("h1", LS, 1, false), ("ls3", 3, 0, false)] {
                if !case(&eng, &format!("{name}_{tag}"), d, &ks, seed, ls, fl, lie, false) {
                    fails.push(format!("{name}_{tag}"));
                }
            }
        }
    }
    // Negative controls: a fault in the streamed side's leaves must differ.
    if set == "small" || set == "all" {
        for (name, d, ks) in [("neg_w", 10usize, vec![K::W2, K::W1]), ("neg_t", 12, vec![K::Y, K::T]), ("neg_r", 9, vec![K::R(8); 3])] {
            if case(&eng, name, d, &ks, 0xBAD0 + d as u64, LS, 0, false, true) {
                fails.push(format!("{name}_not_caught"));
            }
        }
    }
    if fails.is_empty() {
        println!("E1FT_GATE_PASS set={set} {}", build_tag());
    } else {
        println!("E1FT_GATE_FAIL set={set} {fails:?}");
        panic!("E1FT_GATE_FAIL {fails:?}");
    }
}

fn proof_digest(p: &FtBatchProof<C3>, z: &[C3]) -> String {
    let mut h = Blake3Chain::new(b"e1ft-proof-digest", 0, 0, &[0u8; 32]);
    h.absorb(Tag::new(b"p"), &proof_bytes(p, z));
    hex8(&h.digest())
}

/// Named refusals, driver agreement, and the fallback paths of mode 1.
#[test]
fn e1ft_refusals_and_fallback() {
    let _g = e1_lock();
    let eng = Eng::new().expect("engine");
    let mut fails: Vec<String> = Vec::new();
    let mut g = Rng(0xE1F7_0E30);
    let d = 10usize;
    let n = 1usize << d;
    // 1. Named refusals; the driver refuses the same shapes before any event.
    let w1 = make(&eng, K::W1, d, &mut g);
    let y = make(&eng, K::Y, d, &mut g);
    let t = make(&eng, K::T, d, &mut g);
    let r = make(&eng, K::R(8), d, &mut g);
    let lr = leaf(&r, d);
    let bad_t = match &t {
        Src::T { gamma, mu, m, rt, .. } => Leaf::T { gamma: *gamma, mu: *mu, m: m.ptr(), rt: *rt, widths: vec![0] },
        _ => unreachable!(),
    };
    let long_w = match &w1 {
        Src::W { gamma, col, pts, .. } => {
            let mut p = pts[0].clone();
            p.1.push(p.0);
            Leaf::W { gamma: *gamma, col: col.ptr(), pts: vec![p] }
        }
        _ => unreachable!(),
    };
    let order = vec![leaf(&y, d), leaf(&w1, d)];
    let many: Vec<Leaf> = (0..NT_MAX + 1).map(|_| leaf(&r, d)).collect();
    let checks: Vec<(&str, usize, &[Leaf], &str, bool)> = vec![
        ("order", d, &order[..], "table_before_witness", true),
        ("t_width_0", d, std::slice::from_ref(&bad_t), "t_layout", true),
        ("w_long_raw", d, std::slice::from_ref(&long_w), "w_point_length_not_depth", false),
        ("nt_1025", d, &many[..], "trees_over_gated_max", false),
        ("depth_27", 27, std::slice::from_ref(&lr), "depth_over_gated_max", false),
        ("depth_5", 5, std::slice::from_ref(&lr), "depth_below_ls_plus_2", false),
    ];
    for (name, dd, lv, want, drv) in checks {
        let got = refusal(dd, lv);
        let mut line = format!("E1FT_REFUSAL case={name} refusal={got:?} want={want}");
        let mut ok = got == Some(want);
        if drv {
            let mut c = chain();
            let rc = match dev_ft_stream::<C3, _>(&eng, dd, lv, None, LS, 0, &mut c).expect("dev_ft_stream") {
                Ok(_) => 0,
                Err((rc, s, ev)) => {
                    ok &= ev == 0 && s.scrub_fail == 0;
                    rc
                }
            };
            ok &= rc == 2;
            line += &format!(" driver_rc={rc}");
        }
        println!("{line} {}", if ok { "OK" } else { "FAIL" });
        if !ok {
            fails.push(name.into());
        }
    }
    // 2. Fallback in mode 1: forced no-fit (rc 7) and a forced fault after the
    // build (rc 5, every buffer live): same proof and chain as dev_ft_by.
    let srcs = vec![make(&eng, K::W2, d, &mut g), make(&eng, K::W1, d, &mut g), make(&eng, K::Y, d, &mut g)];
    let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
        fill_tree(&eng, &srcs[t], n, pp, qp);
        Ok(())
    };
    let mut c0 = chain();
    let (p0, z0) = dev_ft_by::<C3, _>(&eng, srcs.len(), d, &mut fill, None, &mut c0).expect("dev_ft_by");
    let want = (proof_digest(&p0, &z0), hex8(&c0.digest()));
    for (name, fl, rc_want) in [("nofit", FL_NOFIT, 7), ("fault", FL_FAULT, 5)] {
        let mut c = chain();
        let (rc, s, ev) = match dev_ft_stream::<C3, _>(&eng, d, &leaves, None, LS, fl, &mut c).expect("dev_ft_stream") {
            Ok(_) => (0, Stats::default(), 0),
            Err(e) => e,
        };
        let mut c1 = chain();
        let (p1, z1) = dev_ft_e1_m::<C3, _>(1, fl, &eng, srcs.len(), d, &leaves, &mut fill, None, &mut c1).expect("dev_ft_e1_m");
        let got = (proof_digest(&p1, &z1), hex8(&c1.digest()));
        let ok = rc == rc_want && ev == 0 && s.scrub_fail == 0 && s.held_b == 0 && got == want;
        println!(
            "E1FT_FALLBACK_TEST case={name} rc={rc} events={ev} scrub_fail={} held_B={} need_B={} free_B={} proof={} chain={} \
             dev_ft_by proof={} chain={} {}",
            s.scrub_fail,
            s.held_b,
            s.need_b,
            s.free_b,
            got.0,
            got.1,
            want.0,
            want.1,
            if ok { "OK" } else { "FAIL" }
        );
        if !ok {
            fails.push(name.into());
        }
    }
    // 3. A batch that cannot fit is refused before any allocation or event.
    let huge: Vec<Leaf> = (0..NT_MAX).map(|_| leaf(&r, d)).collect();
    let mut c = chain();
    let (rc, s, ev) = match dev_ft_stream::<C3, _>(&eng, DEPTH_MAX, &huge, None, LS, 0, &mut c).expect("dev_ft_stream") {
        Ok(_) => (0, Stats::default(), 0),
        Err(e) => e,
    };
    let ok = rc == 7 && ev == 0 && s.need_b > s.free_b && s.scrub_fail == 0;
    println!(
        "E1FT_NOFIT_TEST depth={DEPTH_MAX} nt={NT_MAX} rc={rc} events={ev} need_B={} free_B={} {}",
        s.need_b,
        s.free_b,
        if ok { "OK" } else { "FAIL" }
    );
    if !ok {
        fails.push("nofit_real".into());
    }
    if fails.is_empty() {
        println!("E1FT_REFUSAL_PASS {}", build_tag());
    } else {
        println!("E1FT_REFUSAL_FAIL {fails:?}");
        panic!("E1FT_REFUSAL_FAIL {fails:?}");
    }
}

/// 1 callback error injected in the middle of a streamed FT: the call returns
/// a named `Err` (no abort, no panic) and the driver scrubbed every block.
#[test]
fn e1ft_callback_error_is_a_named_err() {
    let _g = e1_lock();
    use std::sync::atomic::Ordering::SeqCst;
    let eng = Eng::new().expect("engine");
    let mut g = Rng(0xE1F7_0CB0);
    let d = 10usize;
    let srcs = vec![make(&eng, K::W2, d, &mut g), make(&eng, K::W1, d, &mut g), make(&eng, K::Y, d, &mut g)];
    let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    let mut fails: Vec<String> = Vec::new();
    for at in [1usize, 2, 5] {
        INJECT_EVENT.store(at, SeqCst);
        let mut c = chain();
        let got = dev_ft_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut c);
        INJECT_EVENT.store(usize::MAX, SeqCst);
        let s = LAST_STATS.lock().expect("stats lock").expect("driver ran");
        let msg = got.as_ref().err().cloned().unwrap_or_default();
        let ok = msg.contains("E1FT_CALLBACK rc=8") && msg.contains("injected callback error");
        let ok = ok && s.scrub_fail == 0 && s.held_b == 0 && s.scrubbed > 0
            && s.scrubbed == s.allocs - s.released;
        println!("E1FT_CB_TEST at={at} err={msg:?} scrubbed={} of {} scrub_fail={} held_B={} {}", s.scrubbed, s.allocs - s.released, s.scrub_fail, s.held_b, if ok { "OK" } else { "FAIL" });
        if !ok {
            fails.push(format!("at{at}"));
        }
    }
    // The error reaches the caller of the entry as a named Err too.
    INJECT_EVENT.store(3, SeqCst);
    let n = 1usize << d;
    let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
        fill_tree(&eng, &srcs[t], n, pp, qp);
        Ok(())
    };
    let mut c = chain();
    let r = dev_ft_e1_m::<C3, _>(1, 0, &eng, srcs.len(), d, &leaves, &mut fill, None, &mut c);
    INJECT_EVENT.store(usize::MAX, SeqCst);
    let s = LAST_STATS.lock().expect("stats lock").expect("driver ran");
    let ok = r.as_ref().err().is_some_and(|e| e.contains("E1FT_CALLBACK"));
    let ok = ok && s.scrub_fail == 0 && s.scrubbed > 0 && s.scrubbed == s.allocs - s.released;
    println!("E1FT_CB_TEST entry err={:?} {}", r.as_ref().err(), if ok { "OK" } else { "FAIL" });
    if !ok {
        fails.push("entry".into());
    }
    // Without injection the same call still verifies against dev_ft_by.
    let mut c = chain();
    let again = dev_ft_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut c);
    if !matches!(again, Ok(Ok(_))) {
        fails.push("after".into());
    }
    assert!(fails.is_empty(), "E1FT_CB_TEST_FAIL {fails:?}");
}

/// `ZKML_E1_FT` takes unset, 1 or shadow; any other value is named.
#[test]
fn e1ft_flag_values() {
    assert_eq!(parse_mode(None), Ok(0));
    assert_eq!(parse_mode(Some("1")), Ok(1));
    assert_eq!(parse_mode(Some("shadow")), Ok(2));
    for bad in ["0", "", "2", "on", "Shadow", " 1"] {
        let e = parse_mode(Some(bad)).expect_err("refused");
        assert!(e.contains("E1FT_BAD_FLAG") && e.contains(&format!("{bad:?}")), "{e}");
    }
}

// ---- B2 stacked batch (statement version 4, spec v1.4.4 11.9b (a)) ---------

type H3 = Vec<C3>;

fn c3(e: E3) -> C3 {
    to_c::<C3>(e).expect("coords")
}

/// Leaf tables (p, q) of 1 tree on the host, from the `dev_ft_by` fill.
fn leaf_tables(eng: &Eng, s: &Src, d: usize) -> (H3, H3) {
    let n = 1usize << d;
    let mut tab = eng.tab(2 * n).expect("tab");
    let (pp, qp) = (at(&mut tab, 0).expect("p"), at(&mut tab, n).expect("q"));
    fill_tree(eng, s, n, pp, qp);
    let v = eng.download(&tab).expect("download");
    (v[..n].iter().map(|&e| c3(e)).collect(), v[n..].iter().map(|&e| c3(e)).collect())
}

/// MLE of a table over `z.len()` variables, coordinate 0 = bit 0.
fn mle(t: &[C3], z: &[C3]) -> C3 {
    let mut v = t.to_vec();
    for &zi in z {
        v = v.chunks_exact(2).map(|c| c[0] + zi * (c[1] - c[0])).collect();
    }
    v[0]
}

fn eq_pt(a: &[C3], b: &[C3]) -> C3 {
    a.iter().zip(b).fold(C3::one(), |acc, (&x, &y)| acc * (x * y + (C3::one() - x) * (C3::one() - y)))
}

fn bits(t: usize, k: usize) -> Vec<C3> {
    (0..k).map(|b| if (t >> b) & 1 == 1 { C3::one() } else { C3::zero() }).collect()
}

/// Which half of the leaf pair of tree kind `k` the proof sends (1 = q).
fn sends_q(k: &K) -> bool {
    matches!(k, K::R(_) | K::W1 | K::W2 | K::WL(_))
}

/// What a verifier of 11.9b (a) saw; the host model, written from the spec.
#[derive(Default, Debug)]
struct Seen {
    zk: Vec<C3>,
    lam: Vec<C3>,
    r: Vec<Vec<C3>>,
    xi: Vec<C3>,
    z: Vec<C3>,
}

/// Verify 1 stacked batch; `tabs[t]` are the host leaf tables, used for the
/// verifier's own half of each tree (the sent half is checked against the
/// proof only through the un-stack equation). `Err` is the refusing site.
fn verify_stacked(
    d: usize,
    pf: &StackedFt<C3>,
    tabs: &[(H3, H3)],
    ks: &[K],
    ch: &mut Blake3Chain,
    seen: &mut Seen,
) -> Result<(), &'static str> {
    use zkml_reduction::fasr_next::field::interp_at;
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::{FT_CHILDREN, FT_LAYER, FT_ROOTS, SC_CH, SC_ROUND};
    let t = tabs.len();
    let k = stack_k(t);
    let (ft, un) = (&pf.ft, &pf.unstack);
    if ft.roots.len() != t
        || ft.layers.len() != d
        || un.len() != t
        || ft.layers.iter().enumerate().any(|(i, l)| {
            l.children.len() != 1 || l.rounds.len() != k + i || l.rounds.iter().any(|r| r.len() != 2)
        })
    {
        return Err("ProofShape");
    }
    absorb_ext(ch, FT_ROOTS, &ft.roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    if ft.roots.iter().any(|r| r[1] == C3::zero()) {
        return Err("FtRootZero");
    }
    let zk: Vec<C3> = (0..k).map(|_| C3::challenge(ch, FT_STACK)).collect();
    seen.zk = zk.clone();
    let (mut p, mut q) = (C3::zero(), C3::zero());
    for (i, r) in ft.roots.iter().enumerate() {
        let e = eq_pt(&zk, &bits(i, k));
        p += e * r[0];
        q += e * r[1];
    }
    for i in t..(1usize << k) {
        q += eq_pt(&zk, &bits(i, k));
    }
    let mut z = zk;
    for l in &ft.layers {
        let lam = C3::challenge(ch, FT_STACK_LAM);
        seen.lam.push(lam);
        let mut chat = p + lam * q;
        let mut y = Vec::new();
        for (i, m) in l.rounds.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, m);
            let zi = z[i];
            if zi == C3::zero() {
                return Err("ScRoundSum");
            }
            let t1 = (chat - (C3::one() - zi) * m[0]) * zi.inverse().expect("nonzero");
            let r = C3::challenge(ch, SC_CH);
            chat = interp_at(&[m[0], t1, m[1]], r).expect("3 points");
            y.push(r);
        }
        seen.r.push(y.clone());
        absorb_ext(ch, FT_CHILDREN, &l.children[0]);
        let [a0, b0, a1, b1] = l.children[0];
        if a0 * b1 + a1 * b0 + lam * b0 * b1 != chat {
            return Err("FtLayerRelation");
        }
        let xi = C3::challenge(ch, FT_LAYER);
        seen.xi.push(xi);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        z = std::iter::once(xi).chain(y).collect();
    }
    absorb_ext(ch, FT_UNSTACK, un);
    let (zl, zt) = z.split_at(d);
    let (mut sp, mut sq) = (C3::zero(), C3::zero());
    for i in 0..t {
        let e = eq_pt(zt, &bits(i, k));
        let (pub_p, pub_q) = (mle(&tabs[i].0, zl), mle(&tabs[i].1, zl));
        let (vp, vq) = if sends_q(&ks[i]) { (pub_p, un[i]) } else { (un[i], pub_q) };
        sp += e * vp;
        sq += e * vq;
    }
    for i in t..(1usize << k) {
        sq += eq_pt(zt, &bits(i, k));
    }
    if (sp, sq) != (p, q) {
        return Err("FtUnstack");
    }
    // The caller tie: the sent half is the column's own value at zeta_leaf.
    for i in 0..t {
        let want = if sends_q(&ks[i]) { mle(&tabs[i].1, zl) } else { mle(&tabs[i].0, zl) };
        if un[i] != want {
            return Err("LeafTie");
        }
    }
    seen.z = z;
    Ok(())
}

fn hex3(e: &C3) -> String {
    let c = of_c(*e);
    format!("{:016x},{:016x},{:016x}", c[0], c[1], c[2])
}

fn kat_chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"fasr-b2-kat", 0, C3::FIELD_ID, &[7u8; 32])
}

fn kind_name(k: &K) -> &'static str {
    match k {
        K::R(_) => "R",
        K::W1 => "W1",
        K::W2 => "W2",
        K::WL(_) => "WL",
        K::Y => "Y",
        K::T => "T",
    }
}

/// 1 stacked case: prover on a chain, the host model on a fresh chain with
/// the same init; the forgeries each refuse at their site. `kat` writes the
/// KAT block of the case.
#[allow(clippy::too_many_arguments)]
fn stacked_case(
    eng: &Eng,
    name: &str,
    d: usize,
    ks: &[K],
    seed: u64,
    ls: i32,
    flags: i32,
    bad: bool,
    kat: Option<&mut String>,
) -> bool {
    let mut g = Rng(seed);
    let srcs: Vec<Src> = ks.iter().map(|&k| make(eng, k, d, &mut g)).collect();
    let tabs: Vec<(H3, H3)> = srcs.iter().map(|s| leaf_tables(eng, s, d)).collect();
    let mut leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    if bad {
        if let Leaf::R { c, .. } | Leaf::W { gamma: c, .. } | Leaf::Y { gamma: c, .. } | Leaf::T { gamma: c, .. } =
            leaves.last_mut().expect("a tree")
        {
            c[1] = (c[1] + 1) % P;
        }
    }
    let mut pc = kat_chain();
    let t0 = std::time::Instant::now();
    let got = dev_ft_stacked_stream::<C3, _>(eng, d, &leaves, None, ls, flags, &mut pc).expect("stream");
    let secs = t0.elapsed().as_secs_f64();
    let (pf, z, s) = match got {
        Ok(v) => v,
        Err((rc, _, _)) => {
            println!("E1FT_STACK case={name} rc={rc} FAIL");
            return false;
        }
    };
    let mut vc = kat_chain();
    let mut seen = Seen::default();
    let ver = verify_stacked(d, &pf, &tabs, ks, &mut vc, &mut seen);
    let mut ok = if bad { matches!(ver, Err("FtUnstack" | "LeafTie")) } else { ver.is_ok() };
    if !bad {
        ok = ok && seen.z == z && vc.digest() == pc.digest();
    }
    // Forgeries on the honest proof: each must refuse at its site.
    let mut forg: Vec<(&str, &str)> = Vec::new();
    if !bad {
        let mut run = |what: &'static str, site: &'static str, f: &dyn Fn(&mut StackedFt<C3>)| {
            let mut p2 = pf.clone();
            f(&mut p2);
            let mut c = kat_chain();
            let r = verify_stacked(d, &p2, &tabs, ks, &mut c, &mut Seen::default());
            if r != Err(site) {
                forg.push((what, site));
                println!("E1FT_STACK case={name} forgery {what}: got {r:?}, want {site}");
            }
        };
        run("unstack_value", "FtUnstack", &|p| p.unstack[0] += C3::one());
        run("children", "FtLayerRelation", &|p| p.ft.layers[0].children[0][0] += C3::one());
        run("last_children_b1", "FtLayerRelation", &|p| {
            let l = p.ft.layers.last_mut().expect("layer");
            l.children[0][3] += C3::one();
        });
        run("dropped_unstack", "ProofShape", &|p| {
            p.unstack.pop();
        });
        run("root_q_zero", "FtRootZero", &|p| p.ft.roots[0][1] = C3::zero());
        let k = stack_k(ks.len());
        if k + d >= 2 {
            let li = d - 1;
            run("t2_forged", "FtLayerRelation", &|p| p.ft.layers[li].rounds[0][1] += C3::one());
        }
        if k >= 1 {
            run("root_moved", "FtLayerRelation", &|p| p.ft.roots[0][0] += C3::one());
        }
    }
    ok = ok && forg.is_empty();
    let mut h = Blake3Chain::new(b"e1ft-proof-digest", 0, 0, &[0u8; 32]);
    let mut pb = proof_bytes(&pf.ft, &z);
    pb.extend_from_slice(&zkml_reduction::fasr_next::fs::ext_bytes(&pf.unstack));
    h.absorb(Tag::new(b"p"), &pb);
    println!(
        "E1FT_STACK case={name} {} depth={d} nt={} k={} N={} ls={ls} flags={flags} bad={bad} proof_B={} proof_digest={} \
         e1_s={secs:.3} ft_alloc_peak_B={} used_peak_B={} verdict={ver:?} {}",
        if ok { "PASS" } else { "FAIL" },
        ks.len(),
        stack_k(ks.len()),
        d + stack_k(ks.len()),
        pb.len(),
        hex8(&h.digest()),
        s.ft_alloc_peak_b,
        s.used_peak_b,
        build_tag()
    );
    if let (Some(out), true) = (kat, ok && !bad) {
        let k = stack_k(ks.len());
        out.push_str(&format!(
            "CASE {name} n={d} T={} k={k} N={} ls={ls} flags={flags}\n",
            ks.len(),
            d + k
        ));
        for (i, kd) in ks.iter().enumerate() {
            out.push_str(&format!(
                "TREE {i} kind={} sent={} public={}\n",
                kind_name(&kd),
                if sends_q(kd) { "q" } else { "p" },
                if sends_q(kd) { "p" } else { "q" }
            ));
            for (nm, t) in [("P", &tabs[i].0), ("Q", &tabs[i].1)] {
                for (x, v) in t.iter().enumerate() {
                    out.push_str(&format!("LEAF {i} {nm} {x} {}\n", hex3(v)));
                }
            }
        }
        for (i, r) in pf.ft.roots.iter().enumerate() {
            out.push_str(&format!("ROOT {i} P {}\nROOT {i} Q {}\n", hex3(&r[0]), hex3(&r[1])));
        }
        for (i, v) in seen.zk.iter().enumerate() {
            out.push_str(&format!("ZK {i} {}\n", hex3(v)));
        }
        for (j, l) in pf.ft.layers.iter().enumerate() {
            out.push_str(&format!("LAYER {} lambda {}\n", k + j, hex3(&seen.lam[j])));
            for (i, m) in l.rounds.iter().enumerate() {
                out.push_str(&format!(
                    "ROUND {} {i} t0 {} t2 {} r {}\n",
                    k + j,
                    hex3(&m[0]),
                    hex3(&m[1]),
                    hex3(&seen.r[j][i])
                ));
            }
            out.push_str(&format!(
                "CHILDREN {} a0 {} b0 {} a1 {} b1 {}\nXI {} {}\n",
                k + j,
                hex3(&l.children[0][0]),
                hex3(&l.children[0][1]),
                hex3(&l.children[0][2]),
                hex3(&l.children[0][3]),
                k + j,
                hex3(&seen.xi[j])
            ));
        }
        for (i, v) in pf.unstack.iter().enumerate() {
            out.push_str(&format!("UNSTACK {i} {}\n", hex3(v)));
        }
        for (i, v) in z.iter().enumerate() {
            out.push_str(&format!("ZN {i} {}\n", hex3(v)));
        }
        let dg: String = pc.digest().iter().map(|b| format!("{b:02x}")).collect();
        out.push_str(&format!("CHAIN_DIGEST {dg}\nEND {name}\n"));
    }
    ok
}

/// The stacked batch (statement version 4) against the host model of spec
/// 11.9b (a): honest accept with equal chains, forgeries at named sites,
/// pads, T = 1, depth and LS variants, and a planted leaf fault.
/// `E1FT_KAT_OUT` names the file that receives the KAT blocks.
#[test]
fn e1ft_stacked_gate() {
    let _g = e1_lock();
    let eng = Eng::new().expect("engine");
    let mut fails: Vec<String> = Vec::new();
    let mut kat = String::new();
    let mix6 = vec![K::R(5), K::R(5), K::W1, K::W2, K::Y, K::T];
    let cases: Vec<(&str, usize, Vec<K>)> = vec![
        ("kat_t6_d6", 6, mix6.clone()),
        ("kat_t1_d6", 6, vec![K::R(5)]),
        ("t3_d6", 6, rep(K::R(5), 3)),
        ("t2_d7", 7, vec![K::W1, K::Y]),
        ("t5_d8", 8, vec![K::R(8), K::R(8), K::W2, K::Y, K::T]),
        ("t8_d9", 9, rep(K::R(8), 8)),
        ("t9_d10", 10, cat(&[rep(K::R(24), 7), vec![K::W1, K::Y]])),
        ("t65_d13", 13, rep(K::R(24), 65)),
        ("mix_d16", 16, cat(&[rep(K::W1, 6), rep(K::W2, 3), vec![K::Y, K::T]])),
        ("t1_d12_t", 12, vec![K::T]),
    ];
    canon_boundary(&eng, &mut fails);
    let small = std::env::var("E1FT_SMALL").is_ok();
    for (i, (name, d, ks)) in cases.iter().enumerate() {
        if small && !matches!(*name, "kat_t6_d6" | "t9_d10") {
            continue;
        }
        let seed = 0xB2B2_0000 + i as u64;
        let katv = if name.starts_with("kat_") { Some(&mut kat) } else { None };
        if !stacked_case(&eng, name, *d, ks, seed, LS, 2, false, katv) {
            fails.push(name.to_string());
        }
        if *d <= 10 {
            for (tag, ls, fl) in [("h1", LS, 1), ("ls3", 3, 2), ("plain", LS, 0)] {
                if !stacked_case(&eng, &format!("{name}_{tag}"), *d, ks, seed, ls, fl, false, None) {
                    fails.push(format!("{name}_{tag}"));
                }
            }
        }
    }
    for (name, d, ks) in [("neg_r", 9usize, rep(K::R(8), 5)), ("neg_w", 10, vec![K::W2, K::W1, K::Y, K::T]), ("neg_one", 8, vec![K::R(8)])] {
        if !stacked_case(&eng, name, d, &ks, 0xBAD2 + d as u64, LS, 0, true, None) {
            fails.push(format!("{name}_not_caught"));
        }
    }
    if let Ok(set) = std::env::var("E1FT_BYTES") {
        let fl: &[(&str, &[(usize, usize)])] = &[
            ("v3_1x128x1", &[(608, 13), (7, 18), (65, 8), (64, 9), (64, 11), (112, 13), (1, 18), (1, 19), (2, 25)]),
            (
                "v4_1x4096x16_list",
                &[(464, 18), (26, 23), (8, 25), (1, 8), (2, 16), (112, 18), (65, 19), (64, 21), (69, 23), (4, 25)],
            ),
        ];
        for (nm, shapes) in fl.iter().filter(|x| set == "all" || x.0.starts_with(&set)) {
            let (mut tv3, mut tst) = (0usize, 0usize);
            for &(t, d) in shapes.iter() {
                let mut g = Rng(0xB7E5 + (t * 64 + d) as u64);
                let srcs: Vec<Src> = (0..t).map(|_| make(&eng, K::R(24), d, &mut g)).collect();
                let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
                let wire = |f: &FtBatchProof<C3>, extra: usize| {
                    24 * (f.roots.len() * 2
                        + f.layers.iter().map(|l| l.rounds.iter().map(Vec::len).sum::<usize>() + 4 * l.children.len()).sum::<usize>()
                        + extra)
                };
                let (Ok((a, _, _)), Ok((b, _, _))) = (
                    dev_ft_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut kat_chain()).expect("v3"),
                    dev_ft_stacked_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut kat_chain()).expect("stacked"),
                ) else {
                    fails.push(format!("bytes_{t}_{d}"));
                    continue;
                };
                let (bv, bs) = (wire(&a, 0), wire(&b.ft, b.unstack.len()));
                let k = stack_k(t);
                let m3 = 24 * (2 * t + (0..d).map(|j| 4 * j + 4 * t).sum::<usize>());
                let ms = 24 * (2 * t + (k..d + k).map(|j| 2 * j + 4).sum::<usize>() + t);
                println!("E1FT_BYTES set={nm} nt={t} depth={d} k={k} v3_B={bv} stacked_B={bs} model_v3={m3} model_stacked={ms} {}", if (bv, bs) == (m3, ms) { "MODEL_EQUAL" } else { "MODEL_DIFF" });
                if (bv, bs) != (m3, ms) {
                    fails.push(format!("bytes_model_{t}_{d}"));
                }
                tv3 += bv;
                tst += bs;
            }
            println!("E1FT_BYTES_TOTAL set={nm} v3_B={tv3} stacked_B={tst}");
        }
    }
    // Refusal of the entry: a named Err, no fallback exists at version 4.
    let r = {
        let mut g = Rng(1);
        let s = make(&eng, K::R(5), 5, &mut g);
        let mut c = kat_chain();
        dev_ft_e1_stacked::<C3, _>(&eng, 1, 5, &[leaf(&s, 5)], None, &mut c).err()
    };
    if !r.as_deref().is_some_and(|e| e.contains("E1FT_STACK_REFUSED reason=depth_below_ls_plus_2")) {
        fails.push(format!("entry_refusal {r:?}"));
    }
    if let Ok(p) = std::env::var("E1FT_KAT_OUT") {
        std::fs::write(&p, &kat).expect("write kat");
        println!("E1FT_KAT_WRITTEN {p} bytes={}", kat.len());
    }
    if fails.is_empty() {
        println!("E1FT_STACK_GATE_PASS {}", build_tag());
    } else {
        println!("E1FT_STACK_GATE_FAIL {fails:?}");
        panic!("E1FT_STACK_GATE_FAIL {fails:?}");
    }
}

/// `make` with 1 base word planted at entry `pos` (E column: limb 1).
fn make_planted(eng: &Eng, k: K, d: usize, g: &mut Rng, pos: usize, w: u64) -> Src {
    let n = 1usize << d;
    match k {
        K::R(b) => {
            let mut col: Vec<u64> = (0..n).map(|_| g.next() & ((1u64 << b) - 1)).collect();
            col[pos] = w;
            Src::R { a: g.e(), col: eng.upload(&col).expect("col") }
        }
        K::W1 => {
            let pts = vec![(g.e(), (0..d).map(|_| g.e()).collect())];
            let mut col: Vec<u64> = (0..n).map(|_| g.next() & 0xFFFF).collect();
            col[pos] = w;
            Src::W { gamma: g.e(), col: eng.upload(&col).expect("col"), pts, two: false }
        }
        K::Y => {
            let mut v: Vec<E3> = (0..n).map(|_| g.e()).collect();
            v[pos][1] = w;
            Src::Y { gamma: g.e(), y: eng.upload_tab(&v).expect("y") }
        }
        K::T => {
            let rt = (d - 1) as u32;
            let mut widths: Vec<u32> = vec![rt - 1, rt / 2, 8.min(rt - 2), 3];
            widths.sort_unstable_by(|a, b| b.cmp(a));
            widths.dedup();
            let mut m: Vec<u64> = (0..n).map(|_| g.next() % P).collect();
            m[pos] = w;
            Src::T { gamma: g.e(), mu: g.e(), m: eng.upload(&m).expect("m"), rt, widths }
        }
        _ => unreachable!("planted kinds: R, W1, Y, T"),
    }
}

/// Base words 0 and p - 1 are accepted; p, p + 1 and 2^64 - 1 are refused
/// (rc 3, the tree index) by both the v3 and the stacked entry, on each leaf
/// source kind. Kills a `>=` to `>` mutant of `k_canon`.
fn canon_boundary(eng: &Eng, fails: &mut Vec<String>) {
    let d = 7usize;
    for (ki, kind) in [K::R(5), K::W1, K::Y, K::T].into_iter().enumerate() {
        for (w, accept) in [(0u64, true), (P - 1, true), (P, false), (P + 1, false), (u64::MAX, false)] {
            let mut g = Rng(0xCA00 + ki as u64);
            let srcs = vec![make(eng, K::R(5), d, &mut g), make_planted(eng, kind, d, &mut g, 37, w)];
            let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
            let tag = format!("canon_{}_{w:x}", kind_name(&kind));
            let v3 = dev_ft_stream::<C3, _>(eng, d, &leaves, None, LS, 0, &mut chain()).expect("v3");
            let st = dev_ft_stacked_stream::<C3, _>(eng, d, &leaves, None, LS, 0, &mut kat_chain()).expect("stacked");
            let ok = if accept {
                let tabs: Vec<(H3, H3)> = srcs.iter().map(|s| leaf_tables(eng, s, d)).collect();
                let ks = [K::R(5), kind];
                match (&v3, &st) {
                    (Ok(_), Ok((pf, _, _))) => {
                        verify_stacked(d, pf, &tabs, &ks, &mut kat_chain(), &mut Seen::default()).is_ok()
                    }
                    _ => false,
                }
            } else {
                let refused = |e: &(i32, Stats, usize)| e.0 == 3 && e.2 == 0 && e.1.bad_tree == 1;
                matches!(&v3, Err(e) if refused(e)) && matches!(&st, Err(e) if refused(e))
            };
            println!("E1FT_CANON case={tag} accept={accept} {}", if ok { "PASS" } else { "FAIL" });
            if !ok {
                fails.push(tag);
            }
        }
    }
}

/// Chain that starts a nested stream run on its first absorb.
struct Nest<'a> {
    inner: Blake3Chain,
    eng: &'a Eng,
    d: usize,
    leaves: &'a [Leaf],
    nested: Option<Result<(), String>>,
}

impl FsChain for Nest<'_> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        if self.nested.is_none() {
            let r = dev_ft_stacked_stream::<C3, _>(self.eng, self.d, self.leaves, None, LS, 0, &mut kat_chain());
            self.nested = Some(r.map(|_| ()));
        }
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<zkml_reduction::fasr_next::field::B> {
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

fn guard_run(eng: &Eng, d: usize, seed: u64) -> Result<[u8; 32], String> {
    let mut g = Rng(seed);
    let srcs = vec![make(eng, K::R(8), d, &mut g), make(eng, K::W1, d, &mut g), make(eng, K::Y, d, &mut g)];
    let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    let mut c = kat_chain();
    match dev_ft_stacked_stream::<C3, _>(eng, d, &leaves, None, LS, 0, &mut c)? {
        Ok(_) => Ok(c.digest()),
        Err((rc, _, _)) => Err(format!("rc {rc}")),
    }
}

/// Production guard of the engine: 2 concurrent callers are serialized (each
/// proof equals the serial one) and a nested call is refused by name.
#[test]
fn e1ft_stacked_engine_guard() {
    let _g = e1_lock();
    let d = 13usize;
    let eng = Eng::new().expect("engine");
    let want: Vec<[u8; 32]> = (0..2).map(|i| guard_run(&eng, d, 0xE16A_0000 + i).expect("serial")).collect();
    MAX_INFLIGHT.store(0, std::sync::atomic::Ordering::SeqCst);
    let bar = std::sync::Arc::new(std::sync::Barrier::new(2));
    let hs: Vec<_> = (0..2u64)
        .map(|i| {
            let bar = bar.clone();
            std::thread::spawn(move || {
                let eng = Eng::new().expect("engine");
                (0..8)
                    .map(|_| {
                        bar.wait();
                        guard_run(&eng, d, 0xE16A_0000 + i)
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for (i, h) in hs.into_iter().enumerate() {
        for r in h.join().expect("thread") {
            assert_eq!(r, Ok(want[i]), "thread {i}: concurrent caller gives the serial proof");
        }
    }
    let mx = MAX_INFLIGHT.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(mx, 1, "at most 1 stream run in flight, saw {mx}");
    let mut g = Rng(0xE16A_9999);
    let srcs = vec![make(&eng, K::R(8), d, &mut g), make(&eng, K::W1, d, &mut g)];
    let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
    let mut nest = Nest { inner: kat_chain(), eng: &eng, d, leaves: &leaves, nested: None };
    let outer = dev_ft_stacked_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut nest).expect("outer");
    assert!(outer.is_ok(), "the outer run is not harmed by the refused nested call");
    let msg = nest.nested.expect("nested call made").err().unwrap_or_default();
    println!("E1FT_GUARD nested: {msg}");
    assert!(msg.contains("E1FT_REENTRY"), "nested call refused by name, got {msg:?}");
    println!("E1FT_GUARD_PASS");
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[v.len() / 2]
}

/// S-T10 (spec 11.9b): stacked vs per-batch FT time per leaf on the same
/// leaves. Only with `E1FT_ST10=<reps>` (shape list `E1FT_ST10_SET`: `a`
/// depth 13 to 21, `b` adds depth 23). Run on the quiet bench under cap.sh.
#[test]
fn e1ft_st10_stacked_vs_per_batch() {
    let Ok(reps) = std::env::var("E1FT_ST10").map(|s| s.parse::<usize>().unwrap_or(5)) else {
        return;
    };
    let _g = e1_lock();
    let eng = Eng::new().expect("engine");
    let mut shapes: Vec<(usize, usize)> = vec![(608, 13), (65, 8), (64, 9), (112, 13), (7, 18), (112, 18), (464, 18), (65, 19), (64, 21)];
    if std::env::var("E1FT_ST10_SET").as_deref() == Ok("b") {
        shapes.push((69, 23));
    }
    for (t, d) in shapes {
        let mut g = Rng(0x5710 + (t * 64 + d) as u64);
        let srcs: Vec<Src> = (0..t).map(|_| make(&eng, K::R(24), d, &mut g)).collect();
        let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
        let (mut tv, mut ts) = (Vec::new(), Vec::new());
        for r in 0..=reps {
            let t0 = std::time::Instant::now();
            let a = dev_ft_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut kat_chain()).expect("v3");
            let sv = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            let b = dev_ft_stacked_stream::<C3, _>(&eng, d, &leaves, None, LS, 0, &mut kat_chain()).expect("stacked");
            let ss = t1.elapsed().as_secs_f64() * 1e3;
            assert!(a.is_ok() && b.is_ok(), "shape {t}x{d} ran");
            if r > 0 {
                tv.push(sv);
                ts.push(ss);
            }
        }
        let (mv, ms) = (median(&mut tv), median(&mut ts));
        let leaves_n = (t as f64) * (1u64 << d) as f64;
        println!(
            "E1FT_ST10 T={t} depth={d} reps={reps} v3_ms={mv:.2} stacked_ms={ms:.2} ratio={:.3} v3_ns_leaf={:.4} stacked_ns_leaf={:.4} v3_range={:.2}-{:.2} st_range={:.2}-{:.2}",
            ms / mv,
            mv * 1e6 / leaves_n,
            ms * 1e6 / leaves_n,
            tv[0],
            tv[tv.len() - 1],
            ts[0],
            ts[ts.len() - 1]
        );
    }
}

/// W8B-core coverage (G-2/G-4/G-5): exercises e1ft flags `16|32`, `1` (force_h1), `2` (selfcheck),
/// split and non-split round tables, `n >= 14` (`ehi_len == 0`) and `n <= 11` (`ehi_len > 0` and
/// `m == n`), asserts bit-equality between EQDEV off (host eq_table + k_eq2) and EQDEV on
/// (C2b 1-slab + C2c per-layer k_eq_jobs), checks R-10 `need_B` + flag 4 (`FL_NOFIT` -> rc 7),
/// and includes a planted leaf-corruption control.
#[test]
fn e1ft_w8b_flag_matrix_and_eqdev_parity() {
    // Lock order: always take e1_lock() before pool_iso::hooks() so --test-threads=4 cannot
    // deadlock against other e1_lock() holders that enter pool_iso::entry() (read lock).
    let _g = e1_lock();
    let _hooks = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    const FL_FORCE_H1: i32 = 1;
    const FL_SELFCHECK: i32 = 2;
    const E_B: u64 = 24;
    const EQJOB_B: u64 = 24;
    // Exact W8A base (760e2f227987) R-10 need_B formula on GPUs with sms <= 256 (H100: 132).
    fn w8a_base_need_b(d: usize, ls: i32, leaves: &[Leaf]) -> u64 {
        const E: u64 = 24;
        const NODE_B: u64 = 48;
        const TREEDEV_B: u64 = 1608;
        const PTR_B: u64 = 8;
        const FT_LS_MAX: u32 = 5;
        const FT_MM: usize = (FT_LS_MAX as usize) + 2;
        const FT_WRS: u64 = 24;
        const FT_RBLK: u64 = 2048;
        const MIB2: u64 = 2u64 << 20;

        let t_cnt = leaves.len() as u64;
        let lobits = d / 2;
        let mut elo_len = 0u64;
        let mut ehi_len = 0u64;
        for m in 0..FT_MM.min(d + 1) {
            let elb = lobits.saturating_sub(m);
            elo_len += 1u64 << elb;
            if m > lobits {
                ehi_len += 1u64 << (d - m);
            }
        }
        let eqcap = 1u64 << ((d + 1) / 2);
        let stored_shift = (d as i32 - ls + 1) as u32;
        let mut need = t_cnt * NODE_B * (1u64 << stored_shift);
        need += (3 * FT_RBLK + 2 * eqcap + (1u64 << FT_LS_MAX)) * E;
        need += 4 + t_cnt * (TREEDEV_B + 10 * E + 4 * PTR_B + 4 * FT_WRS * E);
        let mut nal = 20 + 2 * u64::from(stored_shift) + 3 * (d as u64);
        for lf in leaves {
            if let Leaf::W { pts, .. } = lf {
                let q = pts.len() as u64;
                need += q * (((1u64 << lobits) + (1u64 << (d - lobits)) + elo_len + ehi_len) * E)
                    + (2 + 16 * q) * E;
                nal += 4 * q + 1;
            }
        }
        need + nal * MIB2
    }
    let eng = Eng::new().expect("engine");
    let mut g = Rng(0xE1F7_8B01);
    let kinds = [K::R(8), K::W2, K::W1, K::Y, K::T];
    let shapes: &[(&str, usize, i32)] = &[
        ("d14_ge14_split", 14, LS),
        ("d10_le11_ehi", 10, LS),
        ("d6_ls2_nonsplit_meqn", 6, 2),
    ];
    let mut need_by_d: Vec<(usize, u64, u64, u64)> = Vec::new();
    let mut cases_run = 0usize;

    for &(name, d, ls) in shapes {
        let srcs: Vec<Src> = kinds.iter().map(|&k| make(&eng, k, d, &mut g)).collect();
        let leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();

        for base in [FL_STACKED, 0] {
            let mut c_ref = chain();
            let (p_ref, z_ref, u_ref, s_ref) = dev_ft_stream_exact_flags::<C3, _>(&eng, d, &leaves, None, ls, base, &mut c_ref)
                .expect("eqdev-off driver")
                .unwrap_or_else(|(rc, _, _)| panic!("{name} base={base} eqdev-off rc={rc}"));
            assert_eq!(s_ref.scrub_fail, 0, "{name} base={base} eqdev-off scrub_fail");
            assert_eq!(s_ref.held_b, 0, "{name} base={base} eqdev-off held_b");
            assert_eq!(s_ref.scrubbed, s_ref.allocs - s_ref.released, "{name} base={base} eqdev-off scrubbed");
            let ref_bytes = proof_bytes(&p_ref, &z_ref);
            let ref_dig = c_ref.digest();

            for fl in [
                base | FL_EQDEV,
                base | FL_FORCE_H1,
                base | FL_FORCE_H1 | FL_EQDEV,
                base | FL_SELFCHECK,
                base | FL_SELFCHECK | FL_EQDEV,
            ] {
                let mut c = chain();
                let (p, z, u, s) = dev_ft_stream_exact_flags::<C3, _>(&eng, d, &leaves, None, ls, fl, &mut c)
                    .expect("flag-matrix driver")
                    .unwrap_or_else(|(rc, _, _)| panic!("{name} flags={fl} rc={rc}"));
                assert_eq!(proof_bytes(&p, &z), ref_bytes, "{name} flags={fl}: proof mismatch vs EQDEV off");
                assert_eq!(u, u_ref, "{name} flags={fl}: unstack mismatch vs EQDEV off");
                assert_eq!(c.digest(), ref_dig, "{name} flags={fl}: transcript digest mismatch vs EQDEV off");
                assert_eq!(s.scrub_fail, 0, "{name} flags={fl}: scrub_fail");
                assert_eq!(s.held_b, 0, "{name} flags={fl}: held_b");
                assert!(s.released > 0, "{name} flags={fl}: expected rel_many/release_scrubbed calls");
                assert_eq!(s.scrubbed, s.allocs - s.released, "{name} flags={fl}: scrubbed count");
                cases_run += 1;
            }
        }

        // G-5: R-10 need_B equals exact W8A base + eqall_cap * E + 2 * n * sizeof(EqJob),
        // and flag 4 (FL_NOFIT) returns rc 7 with 0 allocations and 0 chain events.
        let mut c_nf = chain();
        let err = dev_ft_stream_exact_flags::<C3, _>(&eng, d, &leaves, None, ls, FL_NOFIT | FL_STACKED | FL_EQDEV, &mut c_nf)
            .expect("nofit driver")
            .err()
            .expect("flag 4 must return rc 7");
        let (rc, s_nf, ev) = err;
        let mut eqall_cap = 0u64;
        for rem in 0..(d - 1) {
            let a = rem / 2;
            eqall_cap += (1u64 << a) + (1u64 << (rem - a));
        }
        let base_need_b = w8a_base_need_b(d, ls, &leaves);
        let eqall_delta_b = eqall_cap * E_B + (2 * d as u64) * EQJOB_B;
        assert_eq!(rc, 7, "{name}: flag 4 must return rc 7");
        assert_eq!(ev, 0, "{name}: flag 4 must emit 0 chain events");
        assert_eq!(s_nf.scrub_fail, 0, "{name}: flag 4 scrub_fail");
        assert_eq!(s_nf.allocs, 0, "{name}: flag 4 must make 0 allocations");
        assert_eq!(
            s_nf.need_b.checked_sub(base_need_b),
            Some(eqall_delta_b),
            "{name}: G-5 R-10 need_B delta mismatch: tip={} base={base_need_b} want_delta={eqall_delta_b}",
            s_nf.need_b
        );
        need_by_d.push((d, s_nf.need_b, base_need_b, eqall_delta_b));

        // Negative control: corrupting 1 scalar on leaf 0 must move the proof and digest.
        let mut bad_leaves: Vec<Leaf> = srcs.iter().map(|x| leaf(x, d)).collect();
        if let Leaf::R { c, .. } = &mut bad_leaves[0] {
            c[0] = (c[0] + 1) % P;
        }
        let mut c_ok = chain();
        let (p_ok, z_ok, _, _) = dev_ft_stream_exact_flags::<C3, _>(&eng, d, &leaves, None, ls, FL_STACKED | FL_EQDEV, &mut c_ok)
            .expect("ctrl ok")
            .unwrap_or_else(|(rc, _, _)| panic!("{name} ctrl ok rc={rc}"));
        let mut c_bad = chain();
        let (p_bad, z_bad, _, _) = dev_ft_stream_exact_flags::<C3, _>(&eng, d, &bad_leaves, None, ls, FL_STACKED | FL_EQDEV, &mut c_bad)
            .expect("ctrl bad")
            .unwrap_or_else(|(rc, _, _)| panic!("{name} ctrl bad rc={rc}"));
        assert_ne!(proof_bytes(&p_ok, &z_ok), proof_bytes(&p_bad, &z_bad), "{name}: planted control did not move proof");
        assert_ne!(c_ok.digest(), c_bad.digest(), "{name}: planted control did not move digest");
    }

    assert!(need_by_d[0].1 > need_by_d[1].1, "R-10 need_B at d=14 ({}) must exceed d=10 ({})", need_by_d[0].1, need_by_d[1].1);
    assert_eq!(cases_run, 30, "all 3 shapes x 2 bases x 5 flag variants must execute");

    // W8C-1 failing control: planted scrub-fail holds all live blocks fail-closed without freeing.
    let tiny_src = make(&eng, K::R(8), 6, &mut g);
    let tiny_leaf = [leaf(&tiny_src, 6)];
    let mut c_sf = chain();
    let (sf_rc, s_sf, sf_ev) = dev_ft_stream_exact_flags::<C3, _>(
        &eng,
        6,
        &tiny_leaf,
        None,
        2,
        FL_FAULT | FL_SCRUB_FAIL | FL_STACKED | FL_EQDEV,
        &mut c_sf,
    )
    .expect("scrub-fail driver")
    .err()
    .expect("FL_FAULT | FL_SCRUB_FAIL must return Err");
    assert_eq!(sf_rc, 5, "planted scrub-fail must return rc 5");
    assert_eq!(sf_ev, 0, "planted scrub-fail must emit 0 chain events");
    assert!(s_sf.allocs > 0, "planted scrub-fail must have live allocs");
    assert_eq!(s_sf.released, 0, "planted scrub-fail must not release blocks");
    assert_eq!(s_sf.scrubbed, 0, "planted scrub-fail must not report scrubbed blocks");
    assert_eq!(s_sf.scrub_fail, s_sf.allocs, "every live block must count in scrub_fail");
    assert!(s_sf.held_b > 0, "planted scrub-fail must hold blocks (held_b > 0)");

    println!(
        "E1FT_W8B_FLAG_MATRIX_PASS cases={cases_run} sf_held={} need_d14={} (base={} +{}) need_d10={} (base={} +{}) need_d6={} (base={} +{})",
        s_sf.held_b,
        need_by_d[0].1, need_by_d[0].2, need_by_d[0].3,
        need_by_d[1].1, need_by_d[1].2, need_by_d[1].3,
        need_by_d[2].1, need_by_d[2].2, need_by_d[2].3
    );
}
