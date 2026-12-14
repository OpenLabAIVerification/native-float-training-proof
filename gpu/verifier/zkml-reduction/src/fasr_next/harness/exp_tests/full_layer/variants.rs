//! The exp shape-variant classes (S = 2 and head 1) on 2-head shapes, on the
//! composed layer: k = 2 with the scores matmul of a real `Q K^T`, k = 3
//! with block binders. Each class: its site, its kill (the site off), and
//! the honest twin. The box test runs them at the production exp config.

use super::*;
use crate::fasr_next::field::gl3::Gl3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KillWant {
    Accept,
    Site(Site),
}

/// The message tamper of a class, at field `C`.
#[derive(Clone, Copy, Debug)]
enum Msg {
    BlockFinalLo,
    X0Final,
    TabFinal,
    DHead1,
    SplitV1Head1,
    StatementS1,
}

fn tamper<C: ChallengeField>(m: Msg) -> Tm<C> {
    let one = C::one();
    fn ep<C: ChallengeField>(p: &mut LayerProof<C>) -> &mut crate::fasr_next::exp::ExpProof<C> {
        p.exp.as_mut().unwrap()
    }
    match m {
        Msg::BlockFinalLo => Box::new(move |p, _, _| ep(p).heads[0].blocks[0].finals[0] += one),
        Msg::X0Final => Box::new(move |p, _, _| ep(p).epi.x0_final += one),
        Msg::TabFinal => Box::new(move |p, _, _| ep(p).epi.tab_final += one),
        Msg::DHead1 => Box::new(|_, _, st| st.exp.as_mut().unwrap().d[1][0][0] += 1),
        Msg::SplitV1Head1 => Box::new(move |p, _, _| ep(p).heads[1].split[1] += one),
        Msg::StatementS1 => Box::new(|_, _, st| st.exp.as_mut().unwrap().log_s = 0),
    }
}

struct V {
    name: &'static str,
    cheat: Cheat,
    msg: Option<Msg>,
    site: Site,
    /// `None`: a screen (refused before any body), no kill run.
    kill: Option<KillWant>,
}

fn c(f: &dyn Fn(&mut Cheat)) -> Cheat {
    let mut ch = Cheat::default();
    f(&mut ch);
    ch
}

/// The S = 2 classes (run on a 2-head S = 2 shape).
fn s2_classes() -> Vec<V> {
    vec![
        V {
            name: "S = 2: pushforward Y_hi[0] + 1",
            cheat: c(&|x| x.exp_y_add = Some((0, 1, true))),
            msg: None,
            site: Site::ExpLsIdentity,
            kill: Some(KillWant::Site(Site::ExpHiZero)),
        },
        V {
            name: "S = 2: split v_0 + 1",
            cheat: c(&|x| x.exp_split_add = Some((0, 0, 1))),
            msg: None,
            site: Site::ExpSplit,
            kill: Some(KillWant::Site(Site::ScRoundSum)),
        },
        V {
            name: "S = 2: claim v + 1 of head 1, honest split",
            cheat: c(&|x| x.exp_claim_add = Some((1, 1))),
            msg: None,
            site: Site::ExpSplit,
            kill: Some(KillWant::Accept),
        },
        V {
            name: "S = 2 message: block final lo + 1",
            cheat: Cheat::default(),
            msg: Some(Msg::BlockFinalLo),
            site: Site::ExpFinal,
            kill: Some(KillWant::Site(Site::ExpOpen)),
        },
        V {
            name: "S = 2 message: X0 smax final + 1",
            cheat: Cheat::default(),
            msg: Some(Msg::X0Final),
            site: Site::SmaxFinal,
            kill: Some(KillWant::Site(Site::SmaxOpen)),
        },
        V {
            name: "S = 2 message: TabExp final + 1",
            cheat: Cheat::default(),
            msg: Some(Msg::TabFinal),
            site: Site::ExpIpFinal,
            kill: Some(KillWant::Site(Site::ExpIpSlotCombine)),
        },
        V {
            name: "S = 2 message: statement D_b[0] of head 1 + 1",
            cheat: Cheat::default(),
            msg: Some(Msg::DHead1),
            site: Site::ScRoundSum,
            kill: Some(KillWant::Accept),
        },
        V {
            name: "S = 2 message: statement S = 1 (screen)",
            cheat: Cheat::default(),
            msg: Some(Msg::StatementS1),
            site: Site::Statement,
            kill: None,
        },
    ]
}

/// The head-1 split class (run on a 2-head shape with 2 or more blocks).
fn h1_classes() -> Vec<V> {
    vec![V {
        name: "message: exp/split v_1 of head 1 + 1",
        cheat: Cheat::default(),
        msg: Some(Msg::SplitV1Head1),
        site: Site::ExpSplit,
        kill: Some(KillWant::Site(Site::ScRoundSum)),
    }]
}

fn v2(r: &Run) -> String {
    match &r.modes[0].1 {
        Verdict::Accept => "ACCEPTED".into(),
        Verdict::Slice(s, at, _) => format!("REJECTED at {s:?} ({at})"),
        Verdict::Matmul(h, b, d2, _) => format!("REJECTED at the scores matmul (h {h}, b {b}): {d2}"),
    }
}

fn v3(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(None) => "REJECTED at the block binder".into(),
        Err(s) => format!("REJECTED at {s:?}"),
    }
}

/// The honest twin and every class of `vs` on shape `s`; failed names.
fn run_variants(s: &Shape, mats: &[Mats], vs: &[V]) -> Vec<String> {
    run_variants_h(s, mats, vs, true)
}

/// The classes `keys` names of `vs` after a check that the names of `vs`
/// equal the split's table `table` (no class dropped or added by a split).
fn pick(vs: Vec<V>, keys: &[&str], table: &[&str]) -> Vec<V> {
    let all: Vec<&str> = vs.iter().map(|v| v.name).collect();
    assert_eq!(all, table, "the variants case table equals the class list");
    let vs: Vec<V> = vs.into_iter().filter(|v| keys.contains(&v.name)).collect();
    assert_eq!(vs.len(), keys.len(), "each selected key names 1 class");
    vs
}

/// [`run_variants`]; `honest`: also the honest twin at k = E and k = 3.
fn run_variants_h(s: &Shape, mats: &[Mats], vs: &[V], honest: bool) -> Vec<String> {
    let mut fails = Vec::new();
    let ex = s.st.exp.as_ref().unwrap();
    println!(
        "CONFIG {}: S = {}, H = {}, nd {}, f {}, LB {}, HB {}, RT {}, blocks {:?}",
        s.name,
        1usize << ex.log_s,
        ex.heads(),
        s.nd,
        ex.frac,
        ex.lb,
        ex.hb,
        s.st.rt,
        ex.blocks()
    );
    let e5 = e5_as(s, E5::V5);
    // Keep honest proofs only if a post-prove message variant (default cheat) can reuse them.
    let is_honest_prover = |v: &V| v.msg.is_some();
    let need_honest_reuse = vs.iter().any(is_honest_prover);
    let mut hp2: Option<FullLayerProved<'_>> = None;
    let mut hp3: Option<e3_classes::BoundProved<'_, Gl3>> = None;
    if honest {
        let mut fp = run_full_prove(s, &s.ew, mats, &e5, Mm::Honest, Cheat::default());
        let hr = fp.verify_run(Kill::default(), None);
        if need_honest_reuse {
            hp2 = Some(fp);
        } else {
            drop(fp);
        }
        let mut bp = e3_classes::run_bound_prove::<Gl3>(&s.st, &s.ew, &s.ew, Cheat::default());
        let h3 = bp.verify(None, false, None);
        if need_honest_reuse {
            hp3 = Some(bp);
        } else {
            drop(bp);
        }
        println!("HONEST {} (k = {}): {}; (k = 3): {}", s.name, E::DEGREE, v2(&hr), v3(&h3));
        if !all_accept(&hr) || h3 != Ok(()) {
            fails.push(format!("{} honest", s.name));
        }
    }
    for v in vs {
        let name = format!("{} exp {}", s.name, v.name);
        let site = v.site;
        let t2 = v.msg.map(tamper::<E>);
        let t3 = v.msg.map(tamper::<Gl3>);
        if is_honest_prover(v) {
            assert_eq!(format!("{:?}", v.cheat), format!("{:?}", Cheat::default()));
        }
        let mut owned2;
        let fp = if is_honest_prover(v) {
            hp2.get_or_insert_with(|| run_full_prove(s, &s.ew, mats, &e5, Mm::Honest, Cheat::default()))
        } else {
            owned2 = run_full_prove(s, &s.ew, mats, &e5, Mm::Honest, v.cheat);
            &mut owned2
        };
        let r = fp.verify_run(Kill::default(), t2.as_deref());
        let ok = matches!(&r.modes[0].1, Verdict::Slice(Some(g), ..) if *g == site);
        println!(
            "FORGERY {name} (full layer): {} (expected: {site:?}){}",
            v2(&r),
            if ok { "" } else { " WRONG SITE" }
        );
        let mut ok_k2 = true;
        if let Some(kw) = v.kill {
            let k2 = fp.verify_run(Kill { slice: Some(site), binder: false }, t2.as_deref());
            ok_k2 = match kw {
                KillWant::Accept => all_accept(&k2),
                KillWant::Site(x) => matches!(&k2.modes[0].1, Verdict::Slice(Some(g), ..) if *g == x),
            };
            println!(
                "KILL {name} (full layer), {site:?} off: {} [{}]",
                if ok_k2 { format!("{kw:?} as pre-registered") } else { "UNEXPECTED".into() },
                kill_v(&k2)
            );
        }
        let mut owned3;
        let bp = if is_honest_prover(v) {
            hp3.get_or_insert_with(|| e3_classes::run_bound_prove::<Gl3>(&s.st, &s.ew, &s.ew, Cheat::default()))
        } else {
            owned3 = e3_classes::run_bound_prove::<Gl3>(&s.st, &s.ew, &s.ew, v.cheat);
            &mut owned3
        };
        let r3 = bp.verify(None, false, t3.as_deref());
        let ok3 = r3 == Err(Some(site));
        println!(
            "FORGERY {name} composed with block binders (k = 3): {} (expected: {site:?}){}",
            v3(&r3),
            if ok3 { "" } else { " WRONG SITE" }
        );
        let mut ok_k3 = true;
        if let Some(kw) = v.kill {
            let k3 = bp.verify(Some(site), false, t3.as_deref());
            ok_k3 = match kw {
                KillWant::Accept => k3 == Ok(()),
                KillWant::Site(x) => k3 == Err(Some(x)),
            };
            println!(
                "KILL {name} composed with block binders (k = 3), {site:?} off: {} [{}]",
                if ok_k3 { format!("{kw:?} as pre-registered") } else { "UNEXPECTED".into() },
                v3(&k3).replace("REJECTED", "refused")
            );
        }
        let okk = ok_k2 && ok_k3;
        if !(ok && ok3 && okk) {
            fails.push(name);
        }
    }
    fails
}

/// A 2-head shape from real `Q K^T` scores at `cfg`, and its matmuls.
fn qk_shape(name: &str, cfg: d1::ExpCfg, tab: &d1::TabExp, ns: usize, nd: usize) -> (Shape, Vec<Mats>) {
    let mut scores = Vec::new();
    let mut ints = Vec::new();
    for h in 0..2u64 {
        let (qi, ki) = qk_ints(7 + 31 * h, ns, nd);
        scores.push(raw_scores(ns, nd, &qi, &ki));
        ints.push((qi, ki));
    }
    let r_e: Vec<Vec<E>> = (0..2u64).map(|h| pts(300 + h, 2 * ns)).collect();
    let s = build(name, cfg, tab, ns, nd, scores, r_e).expect("a Q K^T shape builds");
    let mats = ints
        .iter()
        .map(|(qi, ki)| mats_qk(ns, nd, s.f, qi, ki))
        .collect();
    (s, mats)
}

/// Toy exp config (Mac): the same classes on D2's 2-head slices, 1 class
/// per test (the S = 2 shape runs the honest twin with its 1st class).
fn toy_s2(sel: &[&str]) {
    let mut ex = ex_layer(2, 1, 0);
    let ew = honest(&mut ex, 43);
    let s2 = slice_shape(&stmt(ex, 0), &ew);
    let m2: Vec<Mats> = (0..2).map(|h| mats_selector(&s2, h)).collect();
    let vs = pick(s2_classes(), sel, VAR_X2H2_KEYS);
    let fails = run_variants_h(&s2, &m2, &vs, sel.contains(&VAR_X2H2_KEYS[0]));
    println!("VARIANTS toy S = 2 {} RESULT fails={} {fails:?}", sel.join(" "), fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

fn toy_s8() {
    let (st, ew) = std_slice();
    let s8 = slice_shape(&st, &ew);
    let m8: Vec<Mats> = (0..2).map(|h| mats_selector(&s8, h)).collect();
    let vs = pick(h1_classes(), VAR_X16H2_KEYS, VAR_X16H2_KEYS);
    let fails = run_variants_h(&s8, &m8, &vs, true);
    println!("VARIANTS toy S = 8 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_exp_shape_variant_class_00_pushforward_yhi0_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2: pushforward Y_hi[0] + 1"]);
}

#[test]
fn the_exp_shape_variant_class_01_split_v0_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2: split v_0 + 1"]);
}

#[test]
fn the_exp_shape_variant_class_02_claim_head1_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2: claim v + 1 of head 1, honest split"]);
}

#[test]
fn the_exp_shape_variant_class_03_msg_block_final_lo_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2 message: block final lo + 1"]);
}

#[test]
fn the_exp_shape_variant_class_04_msg_x0_final_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2 message: X0 smax final + 1"]);
}

#[test]
fn the_exp_shape_variant_class_05_msg_tab_final_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2 message: TabExp final + 1"]);
}

#[test]
fn the_exp_shape_variant_class_06_msg_stmt_d_head1_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2 message: statement D_b[0] of head 1 + 1"]);
}

#[test]
fn the_exp_shape_variant_class_07_msg_stmt_s1_holds_on_a_two_head_slice() {
    toy_s2(&["S = 2 message: statement S = 1 (screen)"]);
}

#[test]
fn the_exp_shape_variant_class_h1_holds_on_a_two_head_slice() {
    toy_s8();
}

/// Production exp config (EXPC: f 21, LB 25, HB 19), 2 heads, real `Q K^T`
/// scores: X2H2 (S = 2) and X16H2 (S = 16); RT 24 under `FASR_D2_PROD`.
/// 1 class per box test (the former full_layer_expc_shape_variants); the
/// honest twin of a shape runs with its 1st class.
fn var(name: &str, ns: usize, vs: Vec<V>, sel: &[&str], table: &[&str]) {
    let k = kat();
    let (e, tab) = kat_shape(&k, "EXPC", None);
    let (s, m) = qk_shape(name, tab.cfg, &tab, ns, e.nd);
    drop((e, tab));
    let vs = pick(vs, sel, table);
    let fails = run_variants_h(&s, &m, &vs, sel.contains(&table[0]));
    println!("FULL EXPC VARIANTS {name} {} RESULT fails={} {fails:?}", sel.join(" "), fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

fn var_x2h2(sel: &[&str]) {
    var("X2H2", 1, s2_classes(), sel, VAR_X2H2_KEYS)
}

fn var_x16h2(sel: &[&str]) {
    var("X16H2", 4, h1_classes(), sel, VAR_X16H2_KEYS)
}

case_tests!(VAR_X2H2_KEYS, var_x2h2, [
    full_layer_expc_shape_variants_x2h2_00_pushforward_yhi0 => ["S = 2: pushforward Y_hi[0] + 1"],
    full_layer_expc_shape_variants_x2h2_01_split_v0 => ["S = 2: split v_0 + 1"],
    full_layer_expc_shape_variants_x2h2_02_claim_head1 => ["S = 2: claim v + 1 of head 1, honest split"],
    full_layer_expc_shape_variants_x2h2_03_msg_block_final_lo => ["S = 2 message: block final lo + 1"],
    full_layer_expc_shape_variants_x2h2_04_msg_x0_final => ["S = 2 message: X0 smax final + 1"],
    full_layer_expc_shape_variants_x2h2_05_msg_tab_final => ["S = 2 message: TabExp final + 1"],
    full_layer_expc_shape_variants_x2h2_06_msg_stmt_d_head1 => ["S = 2 message: statement D_b[0] of head 1 + 1"],
    full_layer_expc_shape_variants_x2h2_07_msg_stmt_s1 => ["S = 2 message: statement S = 1 (screen)"],
]);

case_tests!(VAR_X16H2_KEYS, var_x16h2, [
    full_layer_expc_shape_variants_x16h2_00_msg_split_v1_head1 => ["message: exp/split v_1 of head 1 + 1"],
]);

/// The 3 order families on a mixed slice whose 2 exp heads use the
/// production exp config (X16H2: EXPC f 21, LB 25, HB 19, S = 16); casts
/// and requant heads at RT 24 under `FASR_D2_PROD` (RT c1exit3_evidence
/// RED-1). 1 case and field per box test (the former
/// full_layer_expc_order_families); the honest reads of a field run with
/// its 1st case.
fn ord(k: usize, sel: &[&str], table: &[&str]) {
    let (ex, ew) = {
        let kt = kat();
        let (e, tab) = kat_shape(&kt, "EXPC", None);
        let (s16, _) = qk_shape("X16H2", tab.cfg, &tab, 4, e.nd);
        (s16.st.exp.unwrap(), s16.ew)
    };
    println!(
        "CONFIG EXPC mixed slice: S = 16, H = 2, f {}, LB {}, HB {}, RT {}",
        ex.frac,
        ex.lb,
        ex.hb,
        rt_t()
    );
    let m = super::super::staged::mixed_around(ex, ew);
    let fails = super::super::staged::order_families_sel(m, "EXPC mixed slice: ", &[k], Some((sel, table)));
    println!("FULL EXPC ORDER FAMILIES k = {k} {} RESULT fails={} {fails:?}", sel.join(" "), fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

fn ord_k2(sel: &[&str]) {
    ord(2, sel, ORD_K2_KEYS)
}

fn ord_k3(sel: &[&str]) {
    ord(3, sel, ORD_K3_KEYS)
}

case_tests!(ORD_K2_KEYS, ord_k2, [
    full_layer_expc_order_families_k2_00_p2_root_first => ["p2_root_first"],
    full_layer_expc_order_families_k2_01_p2_root_last => ["p2_root_last"],
    full_layer_expc_order_families_k2_02_split_root_first => ["split_root_first"],
    full_layer_expc_order_families_k2_03_split_root_last => ["split_root_last"],
    full_layer_expc_order_families_k2_04_drop_exp_unit_0 => ["drop_exp_unit_0"],
    full_layer_expc_order_families_k2_05_drop_exp_unit_1 => ["drop_exp_unit_1"],
]);

case_tests!(ORD_K3_KEYS, ord_k3, [
    full_layer_expc_order_families_k3_00_p2_root_first => ["p2_root_first"],
    full_layer_expc_order_families_k3_01_p2_root_last => ["p2_root_last"],
    full_layer_expc_order_families_k3_02_split_root_first => ["split_root_first"],
    full_layer_expc_order_families_k3_03_split_root_last => ["split_root_last"],
    full_layer_expc_order_families_k3_04_drop_exp_unit_0 => ["drop_exp_unit_0"],
    full_layer_expc_order_families_k3_05_drop_exp_unit_1 => ["drop_exp_unit_1"],
]);

/// The variants and order tables equal their class and case lists.
#[test]
fn the_variants_and_order_case_tables_equal_their_lists() {
    let names = |vs: Vec<V>| vs.iter().map(|v| v.name).collect::<Vec<_>>();
    assert_eq!(names(s2_classes()), VAR_X2H2_KEYS);
    assert_eq!(names(h1_classes()), VAR_X16H2_KEYS);
    assert_eq!(super::super::staged::ORDER_CASE_KEYS, ORD_K2_KEYS);
    assert_eq!(super::super::staged::ORDER_CASE_KEYS, ORD_K3_KEYS);
}
