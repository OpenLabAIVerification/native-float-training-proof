//! Second-author references of `epilogue.rs` against the spec tables, and
//! against the verifier's public API on the same inputs (the verifier and
//! harness are called; their bodies are not used to write the references).

use super::bf16::*;
use super::epilogue::*;
use super::fs::*;
use super::logup::*;
use super::witness::Lookup;
use super::*;
use crate::fasr_next::cast_exact::{
    verify_cast_layer, CastClaim, CastInst, CommitId, LayerProof, LayerStmt, SlotBudget,
};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, Event, RecordingChain, KIND_ABSORB, KIND_SQUEEZE};
use crate::fasr_next::harness::{absorb_p2, phase1, prove_layer, req_witness, Cheat, OpenLog};
use crate::fasr_next::harness::{CastWitness as D2Wit, ReqWitness as D2ReqWit};
use crate::fasr_next::requant::ReqInst;
use crate::fasr_next::site::{clear_reject, last_reject, Site};
use crate::goldilocks::{Goldilocks, Goldilocks2};
use ark_ff::PrimeField;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use zkml_verifier::fasr_next as vf;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 11
}

fn rnd_e(s: &mut u64) -> E2 {
    E2([lcg(s) % P, lcg(s) % P])
}

fn gb(x: u64) -> Goldilocks {
    Goldilocks::from(x)
}

fn bu(b: Goldilocks) -> u64 {
    b.into_bigint().0[0]
}

fn to_c(e: E2) -> Goldilocks2 {
    Goldilocks2::from_coords(&[gb(e.0[0]), gb(e.0[1])]).unwrap()
}

fn from_c(c: &Goldilocks2) -> E2 {
    let v = c.coords();
    E2([bu(v[0]), bu(v[1])])
}

// --- the reference on its own ------------------------------------------------

#[test]
fn ext2_field_laws() {
    assert_eq!(E2::X.mul(E2::X), E2::base(NONRES));
    let mut s = 3u64;
    for _ in 0..200 {
        let (a, b, c) = (rnd_e(&mut s), rnd_e(&mut s), rnd_e(&mut s));
        assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
        assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
        assert_eq!(a.mul(b), b.mul(a));
        assert_eq!(from_c(&(to_c(a) * to_c(b))), a.mul(b), "same field as Pierre's Goldilocks2");
    }
}

#[test]
fn ds_replay_accepts_honest_and_refuses_a_bad_round() {
    // sum_x A(x) B(x) over 4 variables, degree 2, rounds built here.
    let mut s = 11u64;
    let n = 4;
    let a: Vec<E2> = (0..1 << n).map(|_| rnd_e(&mut s)).collect();
    let b: Vec<E2> = (0..1 << n).map(|_| rnd_e(&mut s)).collect();
    let claim = a.iter().zip(&b).fold(E2::ZERO, |t, (x, y)| t.add(x.mul(*y)));
    let (mut fa, mut fb, mut rounds, mut chals) = (a.clone(), b.clone(), vec![], vec![]);
    for _ in 0..n {
        let h = fa.len() / 2;
        let at = |v: &[E2], t: u64, j: usize| v[2 * j].add(v[2 * j + 1].sub(v[2 * j]).scale(t));
        let ev: Vec<E2> = (0..3u64)
            .map(|t| (0..h).fold(E2::ZERO, |acc, j| acc.add(at(&fa, t, j).mul(at(&fb, t, j)))))
            .collect();
        let r = rnd_e(&mut s);
        let fold = |v: &[E2]| (0..h).map(|j| v[2 * j].add(v[2 * j + 1].sub(v[2 * j]).mul(r))).collect::<Vec<_>>();
        fa = fold(&fa);
        fb = fold(&fb);
        rounds.push(ev);
        chals.push(r);
    }
    let end = ds_replay(claim, &rounds, &chals, 2).unwrap();
    assert_eq!(end, mle(&a, &chals).mul(mle(&b, &chals)));
    let mut bad = rounds.clone();
    bad[2][1] = bad[2][1].add(E2::ONE);
    assert_eq!(ds_replay(claim, &bad, &chals, 2), Err(DsRefuse::RoundSum(2)));
    assert_eq!(ds_replay(claim, &rounds[..3], &chals, 2), Err(DsRefuse::Shape));
}

fn table_of(ty: u8, f: u32, sat: bool) -> Box<dyn CodeTable> {
    if ty == TYPE_FP8 {
        Box::new(FracTable::build(CastSpec::PIERRE, f, sat).unwrap())
    } else {
        Box::new(Bf16Table::build(f, false).unwrap())
    }
}

fn ip_inst(global: usize, t: &dyn CodeTable) -> IpInst {
    IpInst { global, sat: t.is_saturable(), f: t.frac(), cols: alphabet_columns(&alphabet_rows(t)) }
}

/// `Y[j] = sum_{x : c(x) = j} eq(r, x)` in `E`.
fn push_e(codes: &[u32], r: &[E2], m: usize) -> Vec<E2> {
    let mut y = vec![E2::ZERO; m];
    for (x, e) in eq_ext(r).into_iter().enumerate() {
        y[codes[x] as usize] = y[codes[x] as usize].add(e);
    }
    y
}

fn col_at(col: &[u64], codes: &[u32], r: &[E2]) -> E2 {
    let v: Vec<u64> = codes.iter().map(|&c| col[c as usize]).collect();
    mle_base(&v, r)
}

#[test]
fn x7_identity_holds_on_honest_pushforwards_and_fails_on_a_moved_unit() {
    let mut s = 5u64;
    let tabs = [table_of(TYPE_FP8, 10, true), table_of(TYPE_FP8, 12, false), table_of(TYPE_BF16, 22, false)];
    let n = 5;
    let mut insts = vec![];
    let mut sinks = vec![];
    let mut y1s = vec![];
    let mut y2s = vec![];
    for (g, t) in tabs.iter().enumerate() {
        let i = ip_inst(g, t.as_ref());
        let rows = i.cols[0].len();
        let codes: Vec<u32> = (0..1 << n).map(|_| (lcg(&mut s) % rows as u64) as u32).collect();
        let (rho, rout): (Vec<E2>, Vec<E2>) = ((0..n).map(|_| rnd_e(&mut s)).collect(), (0..n).map(|_| rnd_e(&mut s)).collect());
        let val = col_at(&i.cols[4], &codes, &rout);
        let y = val.scale(inv_mod(to_field(1i128 << i.f)));
        let sink = IpSink {
            l: col_at(&i.cols[0], &codes, &rho),
            h: col_at(&i.cols[1], &codes, &rho),
            sp: col_at(&i.cols[2], &codes, &rho),
            sn: col_at(&i.cols[3], &codes, &rho),
            y,
        };
        y1s.push(push_e(&codes, &rho, rows));
        y2s.push(push_e(&codes, &rout, rows));
        insts.push(i);
        sinks.push(sink);
    }
    let sq: Vec<E2> = (0..tabs.len() + 4).map(|_| rnd_e(&mut s)).collect();
    let c = IpCoeffs::split(&sq, tabs.len()).unwrap();
    assert!(IpCoeffs::split(&sq[1..], tabs.len()).is_none());
    // one DS per type: fp8 = instances 0, 1; bf16 = instance 2
    for grp in [vec![0usize, 1], vec![2]] {
        let ii: Vec<&IpInst> = grp.iter().map(|&k| &insts[k]).collect();
        let pairs: Vec<(&IpInst, IpSink)> = grp.iter().map(|&k| (&insts[k], sinks[k])).collect();
        let y1: Vec<Vec<E2>> = grp.iter().map(|&k| y1s[k].clone()).collect();
        let mut y2: Vec<Vec<E2>> = grp.iter().map(|&k| y2s[k].clone()).collect();
        assert_eq!(x7_lhs(&c, &ii, &y1, &y2), x7_rhs(&c, &pairs));
        let j = y2[0].iter().position(|v| *v != E2::ZERO).unwrap();
        let val = &ii[0].cols[4];
        let to = (0..val.len()).find(|&k| val[k] != val[j]).unwrap();
        let moved = y2[0][j];
        y2[0][j] = E2::ZERO;
        y2[0][to] = y2[0][to].add(moved);
        assert_ne!(x7_lhs(&c, &ii, &y1, &y2), x7_rhs(&c, &pairs));
    }
}

// --- production tables (1.4 H-7, 2.6 X6) -------------------------------------

fn prod_desc() -> LayerDesc {
    let fp8 = |f, sat, cw, n| CastDesc { ty: TYPE_FP8, f, sat, committed_w: cw, n };
    LayerDesc {
        rt: 24,
        casts: vec![
            fp8(22, true, true, 23),   // n1_wide
            fp8(22, true, false, 18),  // q_roped
            fp8(22, false, true, 23),  // normed
            CastDesc { ty: TYPE_BF16, f: 22, sat: false, committed_w: false, n: 25 },
        ],
        reqs: vec![18],
        exp: (0..4).map(|b| (0, b, [18, 19, 21, 23][b])).collect(),
        smax: Some((17, 128)),
        lb: Some(25),
        hb: Some(19),
    }
}

#[test]
fn h7_production_table_matches_1_4() {
    let bs = budgets(&prod_desc(), 2);
    let get = |c: Commit, slot: usize| *bs.iter().find(|b| b.commit == c && b.slot == slot).unwrap();
    // (name, commit, slot, n_s, m_s, D_s, sum d_i, need at k = 2, at k = 3)
    type Row = (&'static str, Commit, usize, usize, usize, usize, usize, u128, u128);
    let want: [Row; 13] = [
        ("cast w n1_wide", Commit::Cast(0), 0, 23, 13, 1, 3, 164, 246),
        ("normed w", Commit::Cast(2), 0, 23, 9, 1, 2, 110, 165),
        ("cast limb q_roped", Commit::Cast(1), 0, 18, 9, 1, 3, 126, 189),
        ("C_18 c", Commit::Code(18), 0, 18, 5, 0, 0, 10, 15),
        ("requant sigma", Commit::Req(0), 0, 18, 9, 1, 3, 126, 189),
        ("requant m_lo", Commit::Req(0), 1, 18, 13, 1, 3, 134, 201),
        ("exp lo n_b 18", Commit::Exp { h: 0, b: 0 }, 0, 18, 6, 1, 4, 156, 234),
        ("smax", Commit::Smax, 0, 17, 129, 1, 2, 326, 489),
        ("fp8 Y slot", Commit::Y(TYPE_FP8), 0, 8, 6, 1, 2, 44, 66),
        ("bf16 Y slot", Commit::Y(TYPE_BF16), 0, 16, 6, 1, 2, 76, 114),
        ("Y_lo", Commit::YLo, 0, 25, 6, 1, 2, 112, 168),
        ("Y_hi", Commit::YHi, 0, 19, 6, 0, 0, 12, 18),
        ("M_R", Commit::Mr, 0, 25, 5, 0, 0, 10, 15),
    ];
    for (name, c, slot, n, m, d, deg, need2, need3) in want {
        let b = get(c, slot);
        let got = (b.n_s, b.m_s, b.d_s, b.deg_sum, b.need(2), b.need(3));
        assert_eq!(got, (n, m, d, deg, need2, need3), "{name}");
        eprintln!("H7_PROD {name}: n_s {n} m_s {m} D_s {d} sum d_i {deg} need {need2} (k=3: {need3}) of 2^{n}");
    }
    assert!(bs.iter().all(|b| b.ok(2) && b.ok(3)), "every production slot passes");
    let tight = bs.iter().max_by(|a, b| (a.need(2) << b.n_s).cmp(&(b.need(2) << a.n_s))).unwrap();
    assert_eq!(tight.commit, Commit::Y(TYPE_FP8));
    // fp8 Y allows m_s <= 111 at one DS of degree 2, m_s <= 69 at k = 3
    let at = |m| Budget { m_s: m, ..get(Commit::Y(TYPE_FP8), 0) };
    assert!(at(111).ok(2) && !at(112).ok(2));
    assert!(at(69).ok(3) && !at(70).ok(3));
    assert!(h7_refusal(&prod_desc(), 0x07, 2, 2).is_none());
    assert!(h7_refusal(&prod_desc(), 0x07, 3, 2).is_none());
}

/// The v1.2.1 charge, 2 per round at every degree.
fn need_flat2(b: &Budget, k: usize) -> u128 {
    k as u128 * (b.m_s as u128 + 2 * b.n_s as u128 * b.d_s as u128)
}

fn small_cast(sat: bool, n: usize) -> LayerDesc {
    // R = 16 at f = 10: 1 committed limb per leg at RT = 8
    let c = CastDesc { ty: TYPE_FP8, f: 10, sat, committed_w: false, n };
    LayerDesc { rt: 8, casts: vec![c], ..LayerDesc::default() }
}

#[test]
fn h7_degree3_cast_slot_refused_where_degree2_passes() {
    // saturable limb slot, n_s = 5, reps 1: m_s = 5; flat 2 (5 + 10) = 30 < 32,
    // degree 3 gives 2 (5 + 15) = 40
    let d = small_cast(true, 5);
    let r = h7_refusal(&d, 0x01, 2, 1).expect("degree 3 refuses");
    assert_eq!((r.commit, r.slot, r.n_s, r.m_s, r.deg_sum), (Commit::Cast(0), 0, 5, 5, 3));
    assert_eq!((r.need(2), need_flat2(&r, 2)), (40, 30));
    assert!(budgets(&d, 1).iter().all(|b| need_flat2(b, 2) < 1u128 << b.n_s));
    // the same slot at a non-saturable instance has degree 2 and passes
    let d2 = small_cast(false, 5);
    assert!(h7_refusal(&d2, 0x01, 2, 1).is_none());
    let b = budgets(&d2, 1).into_iter().find(|b| b.commit == Commit::Cast(0)).unwrap();
    assert_eq!((b.deg_sum, b.need(2)), (2, 30));
    // open policy: nothing hides, nothing is refused
    assert!(h7_refusal(&d, 0x00, 2, 1).is_none());
}

#[test]
fn h7_degree3_requant_slot_refused_where_degree2_passes() {
    // sigma, n_s = 5, reps 1: m_s = 1 + 2 x 2 = 5; flat 30, degree 3 gives 40
    let d = LayerDesc { rt: 24, reqs: vec![5], ..LayerDesc::default() };
    let r = h7_refusal(&d, 0x05, 2, 1).expect("degree 3 refuses");
    assert_eq!((r.commit, r.slot, r.m_s, r.deg_sum), (Commit::Req(0), 0, 5, 3));
    assert_eq!((r.need(2), need_flat2(&r, 2)), (40, 30));
    // requant hides only under private and acts
    assert!(h7_refusal(&d, 0x01, 2, 1).is_none());
    // at n_s = 6 every requant slot passes at degree 3: m_lo 2 (7 + 18) = 50
    let d6 = LayerDesc { rt: 24, reqs: vec![6], ..LayerDesc::default() };
    let req6: Vec<Budget> = budgets(&d6, 1).into_iter().filter(|b| b.commit == Commit::Req(0)).collect();
    assert_eq!(req6.iter().map(|b| b.need(2)).collect::<Vec<_>>(), [46, 50, 50, 46, 46]);
    assert!(h7_refusal(&d6, 0x05, 2, 1).is_none());
}

#[test]
fn h7_degree4_exp_slots_refused_where_degree2_passes() {
    let d = |n_b| LayerDesc { rt: 24, exp: vec![(0, 0, n_b)], ..LayerDesc::default() };
    // lo, n_b = 5, reps 1: m_s = 4; flat 2 (4 + 10) = 28, degree 4 gives 48
    let r = h7_refusal(&d(5), 0x01, 2, 1).expect("degree 4 refuses");
    assert_eq!((r.commit, r.slot, r.m_s, r.deg_sum), (Commit::Exp { h: 0, b: 0 }, 0, 4, 4));
    assert_eq!((r.need(2), need_flat2(&r, 2)), (48, 28));
    assert!(budgets(&d(5), 1).iter().all(|b| need_flat2(b, 2) < 1u128 << b.n_s));
    // att at reps 2: m_s = 1; flat 2 (1 + 10) = 22, degree 4 gives 42
    let att = budgets(&d(5), 2).into_iter().find(|b| b.slot == 2).unwrap();
    assert_eq!((att.m_s, att.deg_sum, att.need(2), need_flat2(&att, 2)), (1, 4, 42, 22));
    assert!(!att.ok(2) && need_flat2(&att, 2) < 32);
    // n_b = 6 passes at degree 4: 2 (4 + 24) = 56 < 64, att 2 (1 + 24) = 50
    assert!(h7_refusal(&d(6), 0x01, 2, 1).is_none());
    // k = 3 at n_b = 6: lo 3 (4 + 24) = 84 >= 64
    assert_eq!(h7_refusal(&d(6), 0x01, 3, 1).map(|b| (b.slot, b.need(3))), Some((0, 84)));
}

/// Every slot of a sweep of small layers: `need` equals `k (m_s + n_s sum d_i)`
/// with `d_i` from the commitment kind, and the degree-2 slots keep the
/// v1.2.1 value.
#[test]
fn h7_degree_by_kind_sweep() {
    let mut n_diff = 0;
    for n in 3..12 {
        for sat in [false, true] {
            let fp8 = CastDesc { ty: TYPE_FP8, f: 10 + n as u32, sat, committed_w: true, n };
            let bf = CastDesc { ty: TYPE_BF16, f: 22, sat: false, committed_w: false, n };
            let d = LayerDesc {
                rt: 8,
                casts: vec![fp8, bf],
                reqs: vec![n],
                exp: vec![(0, 0, n), (1, 0, n + 1)],
                smax: Some((n, 3)),
                lb: Some(n),
                hb: Some(n),
            };
            for reps in [1, 2] {
                for b in budgets(&d, reps) {
                    let deg = match b.commit {
                        Commit::Cast(0) => [DEG_CAST, DEG_CAST_SAT][sat as usize],
                        Commit::Cast(_) => DEG_CAST,
                        Commit::Req(_) => 3,
                        Commit::Exp { .. } => 4,
                        Commit::Smax | Commit::Y(_) | Commit::YLo => 2,
                        Commit::Code(_) | Commit::YHi | Commit::Mr => 0,
                    };
                    assert_eq!(b.deg_sum, deg * b.d_s, "{b:?}");
                    assert_eq!(b.d_s, (deg > 0) as usize, "{b:?}");
                    for k in [2, 3] {
                        let want = k as u128 * (b.m_s + b.n_s * deg) as u128;
                        assert_eq!(b.need(k), want, "{b:?}");
                        assert_eq!(b.ok(k), want < 1u128 << b.n_s, "{b:?}");
                        if deg <= 2 {
                            assert_eq!(b.need(k), need_flat2(&b, k), "{b:?}");
                        } else if b.ok(k) != (need_flat2(&b, k) < 1u128 << b.n_s) {
                            n_diff += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("H7_SWEEP slots where the degree charge flips the verdict: {n_diff}");
    assert!(n_diff > 0);
}

fn prod_epi() -> EpiShape {
    let mut d = vec![18; 48];
    d.extend([23; 5]);
    d.extend([25; 2]);
    let exp = (0..32).flat_map(|h| (0..4).map(move |b| (h, b, [18, 19, 21, 23][b]))).collect();
    EpiShape { cast_depths: d, exp_blocks: exp, fp8: true, bf16: true, lb: Some(25), hb: Some(19), rt: 24 }
}

fn item_str(i: &Item) -> String {
    match i {
        Item::Code(n) => format!("C_{n}"),
        Item::Exp { h, b } => format!("exp({h},{b})"),
        Item::Mr => "M_R".into(),
        Item::YFp8 => "Y_fp8".into(),
        Item::YBf16 => "Y_bf16".into(),
        Item::YLo => "Y_lo".into(),
        Item::YHi => "Y_hi".into(),
    }
}

fn x6_line(s: &EpiShape, n: usize) -> String {
    let v = x6_order(s, n);
    let mut out = vec![];
    let mut k = 0;
    while k < v.len() {
        if let Item::Exp { b, .. } = v[k] {
            let run = v[k..].iter().take_while(|x| matches!(x, Item::Exp { b: bb, .. } if *bb == b)).count();
            out.push(format!("exp(h,{b}) h=0..{}", run - 1));
            k += run;
        } else {
            out.push(item_str(&v[k]));
            k += 1;
        }
    }
    out.join(", ")
}

#[test]
fn x6_production_order_matches_2_6() {
    let s = prod_epi();
    assert_eq!(batch_depths(&s), vec![8, 16, 18, 19, 21, 23, 25]);
    let want = [
        (8, "Y_fp8"),
        (16, "Y_bf16"),
        (18, "C_18, exp(h,0) h=0..31"),
        (19, "exp(h,1) h=0..31, Y_hi"),
        (21, "exp(h,2) h=0..31"),
        (23, "C_23, exp(h,3) h=0..31"),
        (25, "C_25, M_R, Y_lo"),
    ];
    let mut total = 0;
    for (n, w) in want {
        assert_eq!(x6_line(&s, n), w, "depth {n}");
        total += x6_order(&s, n).len();
    }
    assert_eq!(total, 136, "n_ft_open");
    let all = epilogue_openings(&s);
    assert_eq!(all.len(), 136 + 4);
    assert_eq!(&all[136..], &[Item::YLo, Item::YFp8, Item::YBf16, Item::YHi]);
    // exp blocks run h first within a depth (table order: h, then b)
    let d18 = x6_order(&s, 18);
    assert_eq!(d18[1], Item::Exp { h: 0, b: 0 });
    assert_eq!(d18[2], Item::Exp { h: 1, b: 0 });
}

// --- form-H screen vs the verifier -------------------------------------------

fn d2_req(qb: u32, dmb: u32, form: u8, order: u8, n: u32) -> vf::ReqParams {
    vf::ReqParams { head: 0, out_frac: 10, num_frac: 10, dmb, qb, n_vars: n, order, form }
}

#[test]
fn form_h_screen_agrees_with_d2() {
    let catch = |f: &dyn Fn() -> bool| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok();
    // A: the parameter screen over (qb, dmb, split).
    let (mut agree, mut total, mut acc) = (0, 0, 0);
    let mut diffs = vec![];
    for split in [8u32, 10, 12, 16, 20, 24] {
        for qb in 0..=64u32 {
            for dmb in 0..=64u32 {
                let mine = screen_params(qb, dmb, split).is_ok();
                let theirs = catch(&|| d2_req(qb, dmb, vf::REQ_FORM_H, 0x01, 6).form_h_ok(split));
                total += 1;
                acc += mine as usize;
                if theirs == Some(mine) {
                    agree += 1;
                } else if diffs.len() < 8 {
                    diffs.push((split, qb, dmb, mine, theirs));
                }
            }
        }
    }
    eprintln!("SCREEN_PARAMS agree {agree}/{total} (accepted by D1 {acc}); first diffs {diffs:?}");
    // B: the whole screen with enumerations, the pin and the denominators.
    let (mut agree_b, mut total_b) = (0, 0);
    let mut diffs_b = vec![];
    let pairs = [(13, 14), (31, 32), (30, 32), (32, 32), (31, 33), (24, 32), (25, 25), (38, 25), (31, 31)];
    for (qb, dmb) in pairs {
        let top = if dmb < 64 { 1u64 << dmb } else { u64::MAX };
        let dsets: [Vec<u64>; 6] = [
            vec![1; 4],
            vec![1, 2, top - 1, top],
            vec![0, 1, 2, 3],
            vec![1, top + 1, 2, 3],
            vec![u64::MAX, 1, 1, 1],
            vec![6, 6, 7, 8],
        ];
        for split in [10u32, 24] {
            for form in 0u8..4 {
                for order in 0u8..4 {
                    for pinned in [false, true] {
                        for d in &dsets {
                            let mine = form_h_screen(form, order, qb, dmb, split, pinned, d).is_ok();
                            let ri = ReqInst { p: d2_req(qb, dmb, form, order, 6), row_vars: 2, d: d.clone() };
                            let theirs = catch(&|| ri.p.shape_ok() && ri.screen(split, pinned).is_ok());
                            total_b += 1;
                            if theirs == Some(mine) {
                                agree_b += 1;
                            } else if diffs_b.len() < 12 {
                                diffs_b.push((qb, dmb, split, form, order, pinned, d.clone(), mine, theirs));
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("SCREEN_FULL agree {agree_b}/{total_b}; first diffs {diffs_b:?}");
    assert_eq!(agree, total);
    assert_eq!(agree_b, total_b);
    // the no-wrap equality at (31, 32), and the margin is 0
    assert!(no_wrap(31, 32) && !no_wrap(32, 32) && !no_wrap(31, 33));
    assert_eq!(((1u128 << 31) - 1) * (1 << 32) + (1 << 31), (P as u128 - 1) / 2);
}

// --- the verifier layer slice on reference-built inputs ----------------------

const FX_RT: u32 = 10;

#[derive(Clone)]
struct CastSpecFx {
    kind: u8,
    ty: u8,
    f: u32,
    sat: bool,
    committed: bool,
    n: usize,
}

#[derive(Clone)]
struct Fx {
    name: &'static str,
    policy: u8,
    casts: Vec<CastSpecFx>,
    /// `(n, row_vars)` per requant head.
    reqs: Vec<(usize, u32)>,
    seed: u64,
}

struct Built {
    st: LayerStmt,
    wits: Vec<D2Wit>,
    rws: Vec<D2ReqWit>,
    claims: Vec<CastClaim<Goldilocks2>>,
    rclaims: Vec<CastClaim<Goldilocks2>>,
    tables: Vec<Box<dyn CodeTable>>,
    ys: Vec<E2>,
}

fn c(kind: u8, ty: u8, f: u32, sat: bool, committed: bool, n: usize) -> CastSpecFx {
    CastSpecFx { kind, ty, f, sat, committed, n }
}

fn fx_main(policy: u8) -> Fx {
    use vf::cast_kind::*;
    Fx {
        name: "main",
        policy,
        casts: vec![
            c(N1_WIDE, TYPE_FP8, 10, true, true, 6),
            c(Q_ROPED, TYPE_FP8, 11, true, false, 8),
            c(K, TYPE_BF16, 22, false, false, 6),
            c(V, TYPE_FP8, 11, true, false, 8),
            c(X2, TYPE_FP8, 12, true, false, 11),
            c(NORMED, TYPE_FP8, 10, false, true, 6),
            c(H, TYPE_FP8, 13, false, false, 6),
        ],
        reqs: vec![(6, 3)],
        seed: 0xD1B2B,
    }
}

fn fx_small(policy: u8) -> Fx {
    use vf::cast_kind::*;
    Fx {
        name: "small",
        policy,
        casts: vec![c(N1_WIDE, TYPE_FP8, 10, true, true, 5), c(V, TYPE_BF16, 14, false, false, 6)],
        reqs: vec![(6, 2)],
        seed: 0x5A11,
    }
}

fn fx_req5(policy: u8) -> Fx {
    use vf::cast_kind::*;
    Fx {
        name: "req5",
        policy,
        casts: vec![c(GATE, TYPE_FP8, 12, true, false, 6)],
        reqs: vec![(5, 2), (6, 3)],
        seed: 0x2E95,
    }
}

fn sample_w(s: &mut u64, cs: &CastSpecFx, x: usize) -> i128 {
    let sgn = |s: &mut u64| if lcg(s) & 1 == 0 { 1i128 } else { -1 };
    if cs.ty == TYPE_BF16 {
        let bits = 1 + lcg(s) % 44;
        return sgn(s) * (lcg(s) as i128 & ((1i128 << bits) - 1));
    }
    let t = 480i128 << cs.f;
    let edge = [0, -1, 1, t, -t, t - 1, -(t - 1)];
    if x < edge.len() {
        return edge[x];
    }
    let span = if cs.sat { 600i128 << cs.f } else { t };
    (lcg(s) as i128 % (2 * span + 1)) - span
}

fn req_z(s: &mut u64, x: usize, d: u64) -> i128 {
    let d = d as i128;
    if x == 1 && d % 2 == 0 {
        return -d / 2;
    }
    if x == 2 && d % 2 == 0 {
        return d / 2;
    }
    let q = (lcg(s) % (1 << 12)) as i128 - (1 << 11);
    let r = (lcg(s) as i128 % d) - (d - 1) / 2;
    q * d + r
}

fn build(fx: &Fx) -> Built {
    let mut s = fx.seed;
    let mut casts = vec![];
    let (mut wits, mut claims, mut tables, mut ys) = (vec![], vec![], vec![], vec![]);
    let mut inst = BTreeMap::<u8, u16>::new();
    for cs in &fx.casts {
        let k = inst.entry(cs.kind).or_insert(0);
        let q = vf::CastQuantizer {
            ty: cs.ty,
            grid: if cs.ty == TYPE_FP8 { vf::GRID_PIERRE480 } else { vf::GRID_PIERRE_BF16 },
            tie: vf::TIE_AWAY,
            zero: vf::ZERO_Z1,
            f: cs.f,
            saturable: cs.sat as u8,
        };
        let p = vf::CastParams {
            kind: cs.kind,
            instance: *k,
            q,
            wide_frac: cs.f + 2,
            w_mode: if cs.committed { vf::WMODE_COMMITTED } else { vf::WMODE_VIRTUAL },
            n_vars: cs.n as u32,
        };
        *k += 1;
        casts.push(CastInst::new(p).expect("D2 accepts the site"));
        let t = table_of(cs.ty, cs.f, cs.sat);
        let look = Lookup::new(t.as_ref());
        let w: Vec<i128> = (0..1 << cs.n).map(|x| sample_w(&mut s, cs, x)).collect();
        let codes: Vec<u32> = w.iter().map(|&v| look.code(v).expect("honest w has a code")).collect();
        let rout: Vec<E2> = (0..cs.n).map(|_| rnd_e(&mut s)).collect();
        let cols = alphabet_columns(&alphabet_rows(t.as_ref()));
        let y = col_at(&cols[4], &codes, &rout).scale(inv_mod(to_field(1i128 << cs.f)));
        claims.push(CastClaim { r_out: rout.iter().map(|&e| to_c(e)).collect(), y: to_c(y) });
        wits.push(D2Wit {
            w: w.iter().map(|&v| gb(to_field(v))).collect(),
            codes: codes.iter().map(|&c| c as usize).collect(),
            leg_codes: None,
        });
        tables.push(t);
        ys.push(y);
    }
    let (mut reqs, mut rws, mut rclaims) = (vec![], vec![], vec![]);
    for (h, &(n, rv)) in fx.reqs.iter().enumerate() {
        let d: Vec<u64> = (0..1u64 << rv)
            .map(|r| match r {
                0 => 6,
                1 => 1 << 14,
                _ => 1 + lcg(&mut s) % (1 << 14),
            })
            .collect();
        let p = vf::ReqParams {
            head: h as u16,
            out_frac: 10,
            num_frac: 10,
            dmb: 14,
            qb: 13,
            n_vars: n as u32,
            order: vf::REQ_ORDER_AVN,
            form: vf::REQ_FORM_H,
        };
        let ri = ReqInst { p, row_vars: rv, d };
        let row = |x: usize| x >> (n - rv as usize);
        let z: Vec<i128> = (0..1usize << n).map(|x| req_z(&mut s, x, ri.d[row(x)])).collect();
        let honest = |_: usize, z: i128, d: u64| ((z < 0) as u64, requant_ref(z, d as i128).unsigned_abs() as u64);
        let rw = req_witness(&ri, FX_RT, &z, &ri.d, &honest);
        let qv: Vec<u64> = (0..1usize << n).map(|x| to_field(requant_ref(z[x], ri.d[row(x)] as i128))).collect();
        let rout: Vec<E2> = (0..n).map(|_| rnd_e(&mut s)).collect();
        let y = mle_base(&qv, &rout).scale(inv_mod(to_field(1 << 10)));
        rclaims.push(CastClaim { r_out: rout.iter().map(|&e| to_c(e)).collect(), y: to_c(y) });
        reqs.push(ri);
        rws.push(rw);
    }
    let st = LayerStmt { layer: 0, rt: FX_RT, policy: fx.policy, casts, reqs, exp: None, c2p: false, version: zkml_verifier::fasr_next::STMT_V2 };
    Built { st, wits, rws, claims, rclaims, tables, ys }
}

struct Run {
    verdict: Result<(), Option<Site>>,
    vlog: Vec<OpenLog>,
    pev: Vec<Event>,
    vev: Vec<Event>,
    proof: LayerProof<Goldilocks2>,
}

fn chain(policy: u8) -> RecordingChain<Blake3Chain> {
    RecordingChain::new(Blake3Chain::new(b"fasr-d1-b2b", policy, Goldilocks2::FIELD_ID, &[9u8; 32]))
}

fn run(b: &Built, cheat: Cheat) -> Run {
    let mut ph = phase1(&b.st, &b.wits, &b.rws);
    let mut pch = chain(b.st.policy);
    absorb_p2(&b.st, &ph, &mut pch);
    let proof = prove_layer(&b.st, &mut ph, &b.wits, &b.rws, &b.claims, &b.rclaims, cheat, &mut pch);
    let mut vch = chain(b.st.policy);
    absorb_p2(&b.st, &ph, &mut vch);
    ph.oracle.log.clear();
    clear_reject();
    let r = verify_cast_layer(&b.st, &b.claims, &b.rclaims, &proof, &mut vch, &mut ph.oracle);
    let verdict = if r.is_some() { Ok(()) } else { Err(last_reject()) };
    Run { verdict, vlog: ph.oracle.log.clone(), pev: pch.events, vev: vch.events, proof }
}

fn e_list(b: &[u8]) -> Vec<E2> {
    b.chunks(16).map(|c| E2::from_bytes(c).unwrap()).collect()
}

fn is(e: &Event, kind: u8, tag: &str) -> bool {
    e.kind == kind && e.tag == tag.as_bytes()
}

fn types_of(fx: &Fx) -> Vec<u8> {
    [TYPE_FP8, TYPE_BF16].into_iter().filter(|t| fx.casts.iter().any(|c| c.ty == *t)).collect()
}

/// X7 from a transcript and the proof's C4 finals: one result per type.
fn x7_from_events(fx: &Fx, b: &Built, ev: &[Event], pr: &LayerProof<Goldilocks2>) -> Vec<Result<(), String>> {
    let nc = fx.casts.len();
    let Some(st) = ev.iter().position(|e| is(e, KIND_SQUEEZE, "ls/ip_batch")) else {
        return vec![Err("no ls/ip_batch".into())];
    };
    let sq: Vec<&Event> = ev[st..].iter().take_while(|e| is(e, KIND_SQUEEZE, "ls/ip_batch")).collect();
    let coeffs: Vec<E2> = sq.iter().map(|e| E2::from_bytes(&e.bytes).unwrap()).collect();
    let Some(c) = IpCoeffs::split(&coeffs, nc) else {
        return vec![Err(format!("{} ip_batch squeezes for NC = {nc}", sq.len()))];
    };
    let insts: Vec<IpInst> = b.tables.iter().enumerate().map(|(g, t)| ip_inst(g, t.as_ref())).collect();
    let mut cur = st + nc + 4;
    let mut out = vec![];
    for ty in types_of(fx) {
        let members: Vec<usize> = (0..nc).filter(|&i| fx.casts[i].ty == ty).collect();
        let a = y_depth(ty);
        let (mut rounds, mut chals) = (vec![], vec![]);
        let res = (|| -> Result<(), String> {
            for _ in 0..a {
                let (r, ch) = (ev.get(cur).ok_or("eof")?, ev.get(cur + 1).ok_or("eof")?);
                if !is(r, KIND_ABSORB, "sc/round") || !is(ch, KIND_SQUEEZE, "sc/ch") {
                    return Err(format!("event {cur} is not a round of the type-{ty} DS"));
                }
                rounds.push(e_list(&r.bytes));
                chals.push(E2::from_bytes(&ch.bytes).unwrap());
                cur += 2;
            }
            let fe = ev.get(cur).ok_or("eof")?;
            if !is(fe, KIND_ABSORB, "sc/finals") {
                return Err("no sc/finals".into());
            }
            let finals = e_list(&fe.bytes);
            cur += 1;
            let pairs: Vec<(&IpInst, IpSink)> = members
                .iter()
                .map(|&i| {
                    let f: Vec<E2> = pr.casts[i].finals.iter().map(from_c).collect();
                    let sat = fx.casts[i].sat;
                    let (sp, sn) = if sat { (f[3], f[4]) } else { (E2::ZERO, E2::ZERO) };
                    (&insts[i], IpSink { l: f[1], h: f[2], sp, sn, y: b.ys[i] })
                })
                .collect();
            x7_check(&c, &pairs, &rounds, &chals, &finals).map_err(|e| format!("{e:?}"))?;
            // the Y opening at the DS end: slot_vals in slot order recombine
            let sv = ev.get(cur).ok_or("eof")?;
            if !is(sv, KIND_ABSORB, "sc/slot_vals") {
                return Err("no Y slot_vals after the X7 DS".into());
            }
            let v = e_list(&sv.bytes);
            if v.len() != 2 * members.len() * K2 {
                return Err(format!("{} slot values", v.len()));
            }
            for (q, fin) in finals.iter().enumerate() {
                if recombine(&v[q * K2..(q + 1) * K2]) != *fin {
                    return Err(format!("slot recombination {q}"));
                }
            }
            cur += 1 + clog2(2 * members.len() * K2);
            Ok(())
        })();
        out.push(res);
    }
    out
}

fn epi_shape(fx: &Fx) -> EpiShape {
    EpiShape {
        cast_depths: fx.casts.iter().map(|c| c.n).collect(),
        fp8: fx.casts.iter().any(|c| c.ty == TYPE_FP8),
        bf16: fx.casts.iter().any(|c| c.ty == TYPE_BF16),
        rt: FX_RT,
        ..Default::default()
    }
}

fn layer_desc(fx: &Fx) -> LayerDesc {
    LayerDesc {
        rt: FX_RT,
        casts: fx
            .casts
            .iter()
            .map(|c| CastDesc { ty: c.ty, f: c.f, sat: c.sat, committed_w: c.committed, n: c.n })
            .collect(),
        reqs: fx.reqs.iter().map(|r| r.0).collect(),
        ..Default::default()
    }
}

/// `(slot_vals?, a)` of one X6 or X7 opening.
fn open_shape(fx: &Fx, it: &Item) -> (bool, usize, usize) {
    let ni = |ty: u8| fx.casts.iter().filter(|c| c.ty == ty).count();
    match *it {
        Item::Code(n) => {
            let s = fx.casts.iter().filter(|c| c.n == n).count();
            (false, clog2(s), point_len(n, s))
        }
        Item::Mr => (false, 0, point_len(FX_RT as usize + 1, 1)),
        Item::YFp8 => (true, clog2(2 * ni(TYPE_FP8) * K2), point_len(8, 2 * ni(TYPE_FP8) * K2)),
        Item::YBf16 => (true, clog2(2 * ni(TYPE_BF16) * K2), point_len(16, 2 * ni(TYPE_BF16) * K2)),
        _ => unreachable!("no exp in the D2 slice"),
    }
}

fn item_of(id: &CommitId) -> Option<Item> {
    match *id {
        CommitId::Code(n) => Some(Item::Code(n)),
        CommitId::Mr => Some(Item::Mr),
        CommitId::Y(t) if t == TYPE_FP8 => Some(Item::YFp8),
        CommitId::Y(t) if t == TYPE_BF16 => Some(Item::YBf16),
        _ => None,
    }
}

fn commit_of(id: &CommitId) -> Commit {
    match *id {
        CommitId::CastStack(i) => Commit::Cast(i),
        CommitId::Code(n) => Commit::Code(n),
        CommitId::Mr => Commit::Mr,
        CommitId::Y(t) => Commit::Y(t),
        CommitId::Req(h) => Commit::Req(h),
        other => panic!("no exp commitment in this fixture: {other:?}"),
    }
}

/// X6 on the oracle log: order, point length and hiding flag.
fn x6_log_check(fx: &Fx, log: &[OpenLog]) -> Result<usize, String> {
    let got: Vec<(Item, bool, usize)> =
        log.iter().filter_map(|(id, hid, len)| item_of(id).map(|it| (it, *hid, *len))).collect();
    let want: Vec<(Item, bool, usize)> = epilogue_openings(&epi_shape(fx))
        .into_iter()
        .map(|it| {
            let c = match it {
                Item::Code(n) => Commit::Code(n),
                Item::Mr => Commit::Mr,
                Item::YFp8 => Commit::Y(TYPE_FP8),
                _ => Commit::Y(TYPE_BF16),
            };
            (it, hides(c, fx.policy), open_shape(fx, &it).2)
        })
        .collect();
    if got != want {
        return Err(format!("oracle log {got:?} vs D1 {want:?}"));
    }
    Ok(got.len())
}

/// X6 on the transcript: the opening events after each epilogue FT batch.
fn x6_event_check(fx: &Fx, ev: &[Event]) -> Result<usize, String> {
    let g = ev.iter().rposition(|e| is(e, KIND_SQUEEZE, "ls/gamma")).ok_or("no ls/gamma")?;
    let ip = ev.iter().position(|e| is(e, KIND_SQUEEZE, "ls/ip_batch")).ok_or("no ls/ip_batch")?;
    let roots: Vec<usize> = (g..ip).filter(|&j| is(&ev[j], KIND_ABSORB, "ft/roots")).collect();
    let s = epi_shape(fx);
    let depths = batch_depths(&s);
    if roots.len() != depths.len() {
        return Err(format!("{} epilogue batches vs D1 {}", roots.len(), depths.len()));
    }
    for (k, &n) in depths.iter().enumerate() {
        let end = roots.get(k + 1).copied().unwrap_or(ip);
        let mut st = end;
        while st > roots[k] && (is(&ev[st - 1], KIND_ABSORB, "sc/slot_vals") || is(&ev[st - 1], KIND_SQUEEZE, "sc/slot_point")) {
            st -= 1;
        }
        let got: Vec<String> = ev[st..end].iter().map(|e| String::from_utf8(e.tag.to_vec()).unwrap()).collect();
        let want: Vec<String> = x6_order(&s, n)
            .iter()
            .flat_map(|it| {
                let (sv, a, _) = open_shape(fx, it);
                opening_events(sv, a)
            })
            .map(String::from)
            .collect();
        if got != want {
            return Err(format!("depth {n}: events {got:?} vs D1 {want:?}"));
        }
    }
    Ok(depths.len())
}

/// H-7: verifier `slot_budgets` vs reference `budgets`; `(agree, total)`.
fn h7_compare(fx: &Fx, b: &Built, reps: usize) -> (usize, usize, Vec<String>) {
    let theirs: BTreeMap<(Commit, usize), (usize, usize, usize)> = b
        .st
        .slot_budgets(2, reps)
        .iter()
        .map(|x: &SlotBudget| ((commit_of(&x.id), x.slot), (x.n_s, x.m_s, x.d_s)))
        .collect();
    let mine: BTreeMap<(Commit, usize), (usize, usize, usize)> =
        budgets(&layer_desc(fx), reps).iter().map(|x| ((x.commit, x.slot), (x.n_s, x.m_s, x.d_s))).collect();
    let keys: std::collections::BTreeSet<_> = theirs.keys().chain(mine.keys()).copied().collect();
    let mut diffs = vec![];
    let mut agree = 0;
    for k in &keys {
        if theirs.get(k) == mine.get(k) {
            agree += 1;
        } else {
            diffs.push(format!("{k:?}: D2 {:?} D1 {:?}", theirs.get(k), mine.get(k)));
        }
    }
    (agree, keys.len(), diffs)
}

#[derive(Default)]
struct Tally {
    x7: (usize, usize),
    x6_log: (usize, usize),
    x6_ev: (usize, usize),
    h7_rows: (usize, usize),
    h7_verdict: (usize, usize),
    refusals: (usize, usize),
}

fn bump(t: &mut (usize, usize), ok: bool) {
    t.1 += 1;
    t.0 += ok as usize;
}

fn report(t: &Tally, notes: &[String]) {
    eprintln!("AGREE X7 DS (per type, plus prover = verifier transcript): {}/{}", t.x7.0, t.x7.1);
    eprintln!("AGREE X6 oracle-log order, point length, hiding: {}/{}", t.x6_log.0, t.x6_log.1);
    eprintln!("AGREE X6 transcript events per epilogue batch: {}/{}", t.x6_ev.0, t.x6_ev.1);
    eprintln!("AGREE H-7 slot rows (n_s, m_s, D_s): {}/{}", t.h7_rows.0, t.h7_rows.1);
    eprintln!("AGREE H-7 verdicts: {}/{}", t.h7_verdict.0, t.h7_verdict.1);
    eprintln!("AGREE off-spec prover verdicts: {}/{}", t.refusals.0, t.refusals.1);
    for n in notes {
        eprintln!("NOTE {n}");
    }
    assert!(notes.is_empty(), "{} disagreements", notes.len());
    for x in [t.x7, t.x6_log, t.x6_ev, t.h7_rows, t.h7_verdict, t.refusals] {
        assert_eq!(x.0, x.1);
    }
}

/// Honest harness runs on reference inputs: X7, X6, H-7 vs the reference.
fn agree_on(fixtures: &[Fx]) {
    let mut t = Tally::default();
    let mut notes = vec![];
    for fx in fixtures {
        let b = build(fx);
        let r = run(&b, Cheat::default());
        let mine_refuse = h7_refusal(&layer_desc(fx), fx.policy, 2, 2);
        let d2_refuse = r.verdict == Err(Some(Site::HidingBudget));
        bump(&mut t.h7_verdict, mine_refuse.is_some() == d2_refuse);
        let (a, n, d) = h7_compare(fx, &b, 2);
        t.h7_rows.0 += a;
        t.h7_rows.1 += n;
        if !d.is_empty() {
            notes.push(format!("{} {:#04x} H7 rows: {d:?}", fx.name, fx.policy));
        }
        eprintln!(
            "FX {} policy {:#04x}: D2 verdict {:?}; D1 H-7 refusal {:?}",
            fx.name, fx.policy, r.verdict, mine_refuse.map(|x| (x.commit, x.slot))
        );
        if mine_refuse.is_some() {
            continue;
        }
        if r.verdict != Ok(()) {
            notes.push(format!("{} {:#04x}: honest run refused by D2 {:?}", fx.name, fx.policy, r.verdict));
            continue;
        }
        for (k, res) in x7_from_events(fx, &b, &r.vev, &r.proof).into_iter().enumerate() {
            bump(&mut t.x7, res.is_ok());
            if let Err(e) = res {
                notes.push(format!("{} X7 type {k}: {e}", fx.name));
            }
        }
        let p_eq_v = x7_from_events(fx, &b, &r.pev, &r.proof).iter().all(|x| x.is_ok());
        bump(&mut t.x7, p_eq_v);
        match x6_log_check(fx, &r.vlog) {
            Ok(_) => bump(&mut t.x6_log, true),
            Err(e) => {
                bump(&mut t.x6_log, false);
                notes.push(format!("{} X6 log: {e}", fx.name));
            }
        }
        match x6_event_check(fx, &r.vev) {
            Ok(_) => bump(&mut t.x6_ev, true),
            Err(e) => {
                bump(&mut t.x6_ev, false);
                notes.push(format!("{} X6 events: {e}", fx.name));
            }
        }
    }
    report(&t, &notes);
    assert!(t.h7_verdict.1 > 0 && t.h7_rows.1 > 0);
}

#[test]
fn agree_with_d2_main_fixture() {
    agree_on(&[fx_main(0x00), fx_main(0x07), fx_main(0x01)]);
}

#[test]
fn agree_with_d2_small_fixtures() {
    agree_on(&[fx_small(0x00), fx_small(0x01), fx_small(0x04), fx_small(0x07), fx_req5(0x01), fx_req5(0x07)]);
}

#[test]
fn agree_with_d2_on_off_spec_provers() {
    // The 2 off-spec provers of the harness: both sides must refuse.
    let mut t = Tally::default();
    let fx = fx_main(0x00);
    let b = build(&fx);
    let old = run(&b, Cheat { old_x7: true, ..Cheat::default() });
    let mine_old = x7_from_events(&fx, &b, &old.pev, &old.proof).iter().any(|x| x.is_err());
    eprintln!("CHEAT old_x7: D2 {:?}; D1 refuses {mine_old}", old.verdict);
    bump(&mut t.refusals, old.verdict.is_err() && mine_old);
    // C_8 holds 2 codes here, so it draws 1 slot point and the swap shows.
    let sw = run(&b, Cheat { x6_swap: true, ..Cheat::default() });
    let mine_sw = x6_event_check(&fx, &sw.pev).is_err();
    eprintln!("CHEAT x6_swap: D2 {:?}; D1 refuses {mine_sw}", sw.verdict);
    bump(&mut t.refusals, sw.verdict.is_err() && mine_sw);
    // With 1 code at depth 8, C_8 draws no slot point: the swap is no
    // transcript change, and both sides accept it.
    let keep = |c: &&CastSpecFx| c.kind != vf::cast_kind::V;
    let fx1 = Fx { casts: fx.casts.iter().filter(keep).cloned().collect(), ..fx.clone() };
    let b1 = build(&fx1);
    let sw1 = run(&b1, Cheat { x6_swap: true, ..Cheat::default() });
    let mine_sw1 = x6_event_check(&fx1, &sw1.pev).is_err();
    eprintln!("CHEAT x6_swap, 1-slot C_8: D2 {:?}; D1 refuses {mine_sw1}", sw1.verdict);
    bump(&mut t.refusals, sw1.verdict.is_ok() && !mine_sw1);
    report(&t, &[]);
    assert_eq!(t.refusals.1, 3);
}

// --- Merkle (2.2) ------------------------------------------------------------

fn kat_leaves() -> Vec<[u8; 32]> {
    (0..8u64).map(|j| merkle_leaf(7, &[j, j * j + 1, P - 1 - j]).unwrap()).collect()
}

#[test]
fn merkle_fixed_depth_paths() {
    let lv = kat_leaves();
    let root = merkle_root(&lv);
    for i in 0..8 {
        let path = merkle_path(&lv, i);
        assert!(merkle_verify(&lv[i], i as u64, &path, 3, &root));
        assert!(!merkle_verify(&lv[i], (i ^ 1) as u64, &path, 3, &root));
        assert!(!merkle_verify(&lv[i], i as u64 + 8, &path, 3, &root));
        let mut bad = path.clone();
        bad[1][0] ^= 1;
        assert!(!merkle_verify(&lv[i], i as u64, &bad, 3, &root));
    }
    // An inner node presented as a leaf one level up: the short path is
    // refused because the depth is fixed (nodes carry no height).
    let n01 = merkle_node(&lv[0], &lv[1]);
    let short = merkle_path(&lv, 0)[1..].to_vec();
    assert_eq!(short.len(), 2);
    let mut cur = n01;
    for sib in &short {
        cur = merkle_node(&cur, sib);
    }
    assert_eq!(cur, root, "the short path does reach the root");
    assert!(!merkle_verify(&n01, 0, &short, 3, &root));
    // leaf and node contexts differ for the same 64 bytes
    let mut m = [0u8; 64];
    m[..32].copy_from_slice(&lv[0]);
    m[32..].copy_from_slice(&lv[1]);
    assert_ne!(derive_key(CTX_LEAF, &m), n01);
    assert_eq!(merkle_leaf(7, &[P]), Err(FsError::NonCanonical));
    assert_ne!(merkle_leaf(7, &[1, 2]).unwrap(), merkle_leaf(8, &[1, 2]).unwrap());
    assert_ne!(merkle_leaf(7, &[1, 2]).unwrap(), merkle_leaf_count_len(7, &[1, 2]).unwrap());
}

// --- KAT text: Merkle and the X6 digest --------------------------------------

/// `(id, a)` at layer 0 of the production depth-18 batch (9.1 `pos` table).
fn prod_x6_18_id_a(s: &EpiShape) -> impl Fn(&Item) -> Option<(u32, usize)> {
    let c18 = s.cast_depths.iter().filter(|&&n| n == 18).count();
    move |it: &Item| match *it {
        Item::Code(18) => Some((217u32, clog2(c18))),
        Item::Exp { h, b: 0 } => Some((49 + 4 * h as u32, 1)),
        _ => None,
    }
}

fn kat_pd_digest() -> [u8; 32] {
    let mut pdd = [0u8; 32];
    for k in 0..32 {
        pdd[k] = u8::from_str_radix(&KAT_PD_DIGEST[2 * k..2 * k + 2], 16).unwrap();
    }
    pdd
}

const KAT_PD_DIGEST: &str = "8c42a15c7b379bac24451f45e8a050ed2088f5ff7e8019d9fa3d8dcb95dc5da2";

fn kat_q9b_text() -> String {
    let mut o = String::new();
    let line = |o: &mut String, k: &str, v: String| writeln!(o, "{k}: {v}").unwrap();
    writeln!(o, "# D1 KATs, Q9 remainder (spec v1.2.1 2.2, 2.6, 9.1). BLAKE3 crate blake3 =1.8.5.").unwrap();
    writeln!(o, "# Generated by cast_exact_ref::tests_b2b::kat_file_q9b. All hex is bytes in order.").unwrap();

    writeln!(o, "\n## Merkle leaf: derive_key(merkle leaf, u32 tree_domain ++ u64 len ++ elements)").unwrap();
    writeln!(o, "# len = byte count of the elements (D1 reading); ALT lines use the element count.").unwrap();
    let cases: [(u32, Vec<u64>); 4] = [
        (0, vec![]),
        (1, vec![0]),
        (0x0001_0002, vec![1, 2, 3, P - 1]),
        (0xFFFF_0000, (0..16u64).map(|i| (i * 0x0123_4567_89AB_CDEF) % P).collect()),
    ];
    for (k, (dom, el)) in cases.iter().enumerate() {
        let els: Vec<String> = el.iter().map(|x| x.to_string()).collect();
        line(&mut o, &format!("LEAF{k} input"), format!("tree_domain {dom:#010x}, elements [{}]", els.join(", ")));
        line(&mut o, &format!("LEAF{k}"), hex(&merkle_leaf(*dom, el).unwrap()));
        line(&mut o, &format!("LEAF{k} ALT count-len"), hex(&merkle_leaf_count_len(*dom, el).unwrap()));
    }
    writeln!(o, "\n## Merkle node: derive_key(merkle node, left ++ right), 64 bytes").unwrap();
    let (l0, l1) = (merkle_leaf(1, &[0]).unwrap(), merkle_leaf(0x0001_0002, &[1, 2, 3, P - 1]).unwrap());
    line(&mut o, "NODE input", "left = LEAF1, right = LEAF2".into());
    line(&mut o, "NODE", hex(&merkle_node(&l0, &l1)));
    line(&mut o, "NODE swapped", hex(&merkle_node(&l1, &l0)));
    writeln!(o, "\n## Fixed-depth tree, 8 leaves, leaf j = LEAF(7, [j, j*j + 1, p - 1 - j])").unwrap();
    let lv = kat_leaves();
    for (j, l) in lv.iter().enumerate() {
        line(&mut o, &format!("TREE leaf{j}"), hex(l));
    }
    line(&mut o, "TREE root", hex(&merkle_root(&lv)));
    let path: Vec<String> = merkle_path(&lv, 5).iter().map(|x| hex(x)).collect();
    line(&mut o, "TREE path leaf5 (bottom first)", path.join(" "));

    writeln!(o, "\n## X6 order at the production shape (2.6, arm B), symbolic").unwrap();
    let s = prod_epi();
    for n in batch_depths(&s) {
        line(&mut o, &format!("X6 depth {n}"), x6_line(&s, n));
    }
    let total: usize = batch_depths(&s).iter().map(|&n| x6_order(&s, n).len()).sum();
    line(&mut o, "X6 n_ft_open", total.to_string());
    let x7: Vec<String> = epilogue_openings(&s)[total..].iter().map(item_str).collect();
    line(&mut o, "X7 openings", x7.join(", "));

    writeln!(o, "\n## X6 digest KAT: the depth-18 epilogue batch at the production shape").unwrap();
    writeln!(o, "# Layer l = 0, ids from the 9.1 pos table: C_18 = 217, exp (h, 0) = 49 + 4 h.").unwrap();
    writeln!(o, "# Per opening in X6 order: a x sc/slot_point (k = 2), then the Ligero stub:").unwrap();
    writeln!(o, "# ONE ligero/root absorb of the stub root (u32 id LE x 8). The rest of the").unwrap();
    writeln!(o, "# Ligero opening (mask, value, blend, row_v, queries) is C2 and not in this KAT.").unwrap();
    let pdd = kat_pd_digest();
    line(&mut o, "INIT", "label \"zkml/sound-inference/v1\", policy 0x03, field 0x474c0207, PD digest of kats_v121".into());
    let mut ch = Chain::init(b"zkml/sound-inference/v1", 0x03, FIELD_ID_GL2, &pdd);
    line(&mut o, "X6B S0", hex(&ch.digest()));
    let items = x6_order(&s, 18);
    let steps = x6_stub_run(&mut ch, &items, 2, prod_x6_18_id_a(&s)).unwrap();
    for st in &steps {
        if st.id == 217 || st.id == 49 || st.id == 49 + 4 * 31 {
            let c = st.first.as_ref().unwrap();
            line(&mut o, &format!("X6B id {} a={} first slot_point c0,c1", st.id, st.a), format!("{}, {}", c[0], c[1]));
            line(&mut o, &format!("X6B S after id {} idx={}", st.id, st.idx), hex(&st.state));
        }
    }
    let squeezes: usize = steps.iter().map(|st| st.a).sum();
    line(&mut o, "X6B openings, squeezes", format!("{}, {squeezes}", items.len()));
    line(&mut o, "X6B digest", hex(&ch.digest()));
    o
}

#[test]
fn kat_file_q9b() {
    let k = kat_q9b_text();
    if let Ok(path) = std::env::var("D1_KAT_OUT_Q9B") {
        std::fs::write(path, &k).unwrap();
    }
    eprintln!("KAT Q9B text BLAKE3: {}", blake3::hash(k.as_bytes()).to_hex());
    assert!(k.contains("X6 n_ft_open: 136"));
    assert_eq!(blake3::hash(k.as_bytes()).to_hex().as_str(), KAT_Q9B_HASH);
}

/// The stub digest moves with the X6 order, with `a`, and with an id.
#[test]
fn x6_stub_digest_sees_the_order() {
    let s = prod_epi();
    let run = |items: &[Item], id_a: &dyn Fn(&Item) -> Option<(u32, usize)>| {
        let mut ch = Chain::init(b"zkml/sound-inference/v1", 0x03, FIELD_ID_GL2, &kat_pd_digest());
        x6_stub_run(&mut ch, items, 2, id_a).map(|v| v.last().unwrap().state)
    };
    let ida = prod_x6_18_id_a(&s);
    let items = x6_order(&s, 18);
    assert_eq!(items.len(), 33);
    let honest = run(&items, &ida).unwrap();
    assert_eq!(hex(&honest), "4061a50ad5b2e8326285582893fcb904b0a8de3d6a417117106272cfd1ae4a84");
    let mut sw = items.clone();
    sw.swap(0, 1);
    assert_ne!(run(&sw, &ida).unwrap(), honest, "C_18 after exp(0,0)");
    let mut sw2 = items.clone();
    sw2.swap(1, 2);
    assert_ne!(run(&sw2, &ida).unwrap(), honest, "exp(1,0) before exp(0,0)");
    let short = |it: &Item| ida(it).map(|(id, a)| (id, if id == 217 { a - 1 } else { a }));
    assert_ne!(run(&items, &short).unwrap(), honest, "one slot point fewer");
    let moved = |it: &Item| ida(it).map(|(id, a)| (if id == 49 { 53 } else if id == 53 { 49 } else { id }, a));
    assert_ne!(run(&items, &moved).unwrap(), honest, "ids of 2 exp stacks swapped");
    assert!(run(&[Item::Code(18), Item::YFp8], &ida).is_none(), "a Y stack is not stubbed");
}

/// Pins the Q9B KAT text; a change to any byte above moves it.
const KAT_Q9B_HASH: &str = "a3d1cd863f421e030a1b12b44a882fc6f694f7b61b260aaf1c0eb057d3e40b95";
