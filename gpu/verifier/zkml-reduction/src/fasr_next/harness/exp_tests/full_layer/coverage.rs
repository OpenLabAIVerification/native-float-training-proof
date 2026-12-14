//! Site coverage of the exp side: one forger per exp check that no other
//! class reaches first (the openings, the repetition equalities, the table
//! leaf ties, the X0 and TabExp DS finals with fitted rounds, the IP slot
//! combine, the hi-zero check), each with its kill (the site off) and an
//! honest twin, on the composed layer: k = 2 with the scores matmul, k = 3
//! with block binders (the repetition checks: k = 2).

use super::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::harness::{FtCheat, tree_rep};

/// What the run with the class's site off must give.
#[derive(Clone, Copy, Debug)]
enum KillWant {
    Accept,
    Site(Site),
}

struct Cls {
    /// The stable key of the class (its box test's table entry).
    key: &'static str,
    name: String,
    shape: Shape,
    cheat: Cheat,
    edit: Option<(CommitId, usize)>,
    site: Site,
    kill: KillWant,
    k2_only: bool,
}

fn ft(tree: Tree, fit: bool, all_reps: bool, on_q: bool) -> Option<FtCheat> {
    Some(FtCheat {
        tree,
        fit,
        all_reps,
        on_q,
        honest_layers: false,
    })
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

/// The exp-side classes on `s` (head 0, last block).
fn classes(s: &Shape) -> Vec<Cls> {
    let ex = s.st.exp.as_ref().unwrap();
    let b = ex.blocks().len() - 1;
    let bw = &s.ew.heads[0].blocks[b];
    let mm = exp_prove::mask_col(ex.blocks()[b]);
    let x = (0..bw.lo.len())
        .find(|&x| canon(mm[x]) == 0 && bw.att[x] == 0 && bw.hi[x] > 0)
        .expect("a free hi > 0 cell");
    let (lb, tab) = (ex.lb, ex.tab.clone());
    // lo = u >= 2^LB, hi = 0, A = TabExp[u mod 2^LB], Bz = 1: E4, E5 and X7
    // hold, e at the cell is not 0; only the exp LS identity sees it.
    let mut fw = s.ew.clone();
    {
        let w = &mut fw.heads[0].blocks[b];
        let u = w.lo[x] + (w.hi[x] << lb);
        w.lo[x] = u;
        w.hi[x] = 0;
        w.a[x] = tab[(u % (1 << lb)) as usize];
        w.bz[x] = B::from(1u64);
    }
    let lo_tree = Tree::ExpWit {
        head: 0,
        block: b,
        hi: false,
        rep: 0,
    };
    let lo_tab = Tree::ExpTab { hi: false, rep: 0 };
    let c = |f: &dyn Fn(&mut Cheat)| {
        let mut ch = Cheat::default();
        f(&mut ch);
        ch
    };
    let mk = |key: &'static str, name: &str, shape: Shape, cheat, edit, site, kill, k2_only| Cls {
        key,
        name: name.into(),
        shape,
        cheat,
        edit,
        site,
        kill,
        k2_only,
    };
    // A = TabExp[lo] + 1 at a free hi = 0 cell; Bz = 1 at the hi > 0 cell.
    let x0 = (0..bw.lo.len())
        .find(|&y| canon(mm[y]) == 0 && bw.att[y] == 0 && bw.hi[y] == 0)
        .expect("a free hi = 0 cell");
    let mut fa = s.ew.clone();
    fa.heads[0].blocks[b].a[x0] += B::from(1u64);
    let mut fz = s.ew.clone();
    fz.heads[0].blocks[b].bz[x] = B::from(1u64);
    let same = || restated(s, &s.ew);
    let forged = || restated(s, &fw);
    vec![
        mk(
            "finals_shift",
            &format!("finals lo + 7, hi - 7 / 2^LB at block (0, {b}), E4 and E5 kept"),
            same(),
            c(&|ch| ch.exp_final_shift = Some((0, b))),
            None,
            Site::ExpOpen,
            KillWant::Accept,
            false,
        ),
        mk(
            "commit_expblock",
            &format!("changed commitment ExpBlock(0, {b}) lo[1] + 1"),
            same(),
            Cheat::default(),
            Some((CommitId::ExpBlock(0, b), 1)),
            Site::ExpOpen,
            KillWant::Site(Site::ExpZetaOpen),
            false,
        ),
        mk(
            "commit_smax",
            "changed commitment Smax[1] + 1",
            same(),
            Cheat::default(),
            Some((CommitId::Smax, 1)),
            Site::SmaxOpen,
            KillWant::Accept,
            false,
        ),
        mk(
            "commit_ylo",
            "changed commitment Y_lo[1] + 1",
            same(),
            Cheat::default(),
            Some((CommitId::YLo, 1)),
            Site::ExpYOpen,
            KillWant::Accept,
            false,
        ),
        mk(
            "commit_yhi",
            "changed commitment Y_hi[1] + 1",
            same(),
            Cheat::default(),
            Some((CommitId::YHi, 1)),
            Site::ExpYOpen,
            KillWant::Accept,
            false,
        ),
        mk(
            "leafq_lo_all",
            &format!("exp-witness leaf q of lo tree (0, {b}) moved alike in every repetition"),
            same(),
            c(&|ch| ch.ft = ft(lo_tree, false, true, true)),
            None,
            Site::ExpZetaOpen,
            KillWant::Accept,
            false,
        ),
        mk(
            "leafq_lo_rep1",
            &format!("exp-witness leaf q of lo tree (0, {b}) moved in repetition 1 only"),
            same(),
            c(&|ch| ch.ft = ft(lo_tree, false, false, true)),
            None,
            Site::ExpRepsEqual,
            KillWant::Accept,
            true,
        ),
        mk(
            "leafp_tab_rep1",
            "exp-table leaf p of the TabExp tree moved in repetition 1 only",
            same(),
            c(&|ch| ch.ft = ft(lo_tab, false, false, false)),
            None,
            Site::ExpTabRepsEqual,
            KillWant::Accept,
            true,
        ),
        mk(
            "g3_tab_root",
            &format!("G3 exp-table root lie, every layer fitted, q moved (lo = u >= 2^LB, x {x})"),
            forged(),
            c(&|ch| ch.ft = ft(lo_tab, true, false, true)),
            None,
            Site::ExpTabLeafQ,
            KillWant::Accept,
            false,
        ),
        mk(
            "g3_wit_root",
            &format!("G3 exp-witness root lie, every layer fitted, p moved (lo = u >= 2^LB, x {x})"),
            forged(),
            c(&|ch| ch.ft = ft(tree_rep(lo_tree, 0), true, false, false)),
            None,
            Site::ExpLeafP,
            KillWant::Accept,
            false,
        ),
        mk(
            "a_x7_fit",
            &format!("A = TabExp[lo] + 1 at a free hi = 0 cell (x {x0}), X7 TabExp DS fitted"),
            restated(s, &fa),
            c(&|ch| ch.tab_ip = TabIp::Fit),
            None,
            Site::ExpIpFinal,
            KillWant::Accept,
            false,
        ),
        mk(
            "a_adj_ip",
            &format!("A = TabExp[lo] + 1 (x {x0}), TabExp DS on Y_lo with 1 entry moved, slot values from Y_lo"),
            restated(s, &fa),
            c(&|ch| ch.tab_ip = TabIp::AdjIp),
            None,
            Site::ExpIpSlotCombine,
            KillWant::Accept,
            false,
        ),
        mk(
            "a_adj_commit",
            &format!("A = TabExp[lo] + 1 (x {x0}), Y_lo with 1 entry moved committed, TabExp tree from Y_lo"),
            restated(s, &fa),
            c(&|ch| ch.tab_ip = TabIp::AdjCommit),
            None,
            Site::ExpTabLeafP,
            KillWant::Accept,
            false,
        ),
        mk(
            "bz_hi",
            &format!("Bz = 1 at a free hi > 0 cell (x {x}), Y_hi[0] honest"),
            restated(s, &fz),
            Cheat::default(),
            None,
            Site::ExpHiZero,
            KillWant::Accept,
            false,
        ),
        mk(
            "smax_commit",
            "smax committed with entry 1 + 1 (block finals from the rows), X0 rounds fitted",
            same(),
            c(&|ch| {
                ch.smax_add = Some((1, 1));
                ch.x0_fit = true;
            }),
            None,
            Site::SmaxFinal,
            KillWant::Accept,
            false,
        ),
    ]
}

/// [`exp_side`] for the classes whose keys are in `sel.0`, after a check
/// that the class keys equal the split's table `sel.1` (no class dropped or
/// added); the honest twin runs with the table's 1st class.
fn exp_side_sel(s: &Shape, mats: &[Mats], sel: Option<(&[&str], &[&str])>) -> Vec<String> {
    let mut fails = Vec::new();
    let mut cls = classes(s);
    if let Some((pick, keys)) = sel {
        let all: Vec<&str> = cls.iter().map(|c| c.key).collect();
        assert_eq!(all, keys, "the coverage case table equals the class list");
        cls.retain(|c| pick.contains(&c.key));
        assert_eq!(cls.len(), pick.len(), "each selected key names 1 class");
    }
    if sel.map_or(true, |(pick, keys)| pick.contains(&keys[0])) {
        let e5 = e5_as(s, E5::V5);
        let hr = run_full_t(s, &s.ew, mats, &e5, &Opts::honest_mm(Cheat::default(), Kill::default()), None);
        let h3 = e3_classes::run_bound_t::<Gl3>(&s.st, &s.ew, &s.ew, Cheat::default(), None, false, None);
        println!("HONEST cov {} exp (k = {}): {}; (k = 3): {}", s.name, E::DEGREE, v2(&hr), v3(&h3));
        if !all_accept(&hr) || h3 != Ok(()) {
            fails.push(format!("{} honest", s.name));
        }
    }
    for cl in cls {
        let fs = &cl.shape;
        let name = format!("{} exp cov {}", s.name, cl.name);
        let site = cl.site;
        ORACLE_EDIT.with(|e| e.set(cl.edit));
        let e5f = e5_as(fs, E5::V5);
        let kill_ok2 = |r: &Run| match cl.kill {
            KillWant::Accept => all_accept(r),
            KillWant::Site(k) => matches!(&r.modes[0].1, Verdict::Slice(Some(g), ..) if *g == k),
        };
        let kill_ok3 = |r: &Result<(), Option<Site>>| match cl.kill {
            KillWant::Accept => *r == Ok(()),
            KillWant::Site(k) => *r == Err(Some(k)),
        };
        if cl.k2_only && E::DEGREE != 2 {
            // 1 repetition at k = 3: the RepsEqual sites do not exist there.
            println!("SKIP {name} (full layer): k = 2 only, 1 repetition at k = {}", E::DEGREE);
            ORACLE_EDIT.with(|e| e.set(None));
            continue;
        }
        let mut fp = run_full_prove(fs, &fs.ew, mats, &e5f, Mm::Honest, cl.cheat);
        let r = fp.verify_run(Kill::default(), None);
        let ok = matches!(&r.modes[0].1, Verdict::Slice(Some(g), ..) if *g == site);
        println!(
            "FORGERY {name} (full layer): {} (expected: {site:?}){}",
            v2(&r),
            if ok { "" } else { " WRONG SITE" }
        );
        let k = fp.verify_run(Kill { slice: Some(site), binder: false }, None);
        drop(fp);
        let okk = kill_ok2(&k);
        println!(
            "KILL {name} (full layer), {site:?} off: {} [{}]",
            if okk { format!("{:?} as pre-registered", cl.kill) } else { "UNEXPECTED".into() },
            kill_v(&k)
        );
        if !(ok && okk) {
            fails.push(name.clone());
        }
        if !cl.k2_only {
            let mut bp = e3_classes::run_bound_prove::<Gl3>(&fs.st, &fs.ew, &s.ew, cl.cheat);
            let r = bp.verify(None, false, None);
            let ok = r == Err(Some(site));
            println!(
                "FORGERY {name} composed with block binders (k = 3): {} (expected: {site:?}){}",
                v3(&r),
                if ok { "" } else { " WRONG SITE" }
            );
            let k = bp.verify(Some(site), false, None);
            drop(bp);
            let okk = kill_ok3(&k);
            println!(
                "KILL {name} composed with block binders (k = 3), {site:?} off: {} [{}]",
                if okk { format!("{:?} as pre-registered", cl.kill) } else { "UNEXPECTED".into() },
                v3(&k).replace("REJECTED", "refused")
            );
            if !(ok && okk) {
                fails.push(format!("{name} (k = 3)"));
            }
        }
        ORACLE_EDIT.with(|e| e.set(None));
    }
    fails
}

/// The classes `sel` names on the D2 slice (1 of the 13 tests below; the
/// honest twin runs with the table's 1st class).
fn cov_slice(sel: &[&str]) {
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let mats: Vec<Mats> = (0..ew.heads.len()).map(|h| mats_selector(&s, h)).collect();
    let fails = exp_side_sel(&s, &mats, Some((sel, COV_KEYS)));
    println!("COVERAGE exp side D2 slice {} RESULT fails={} {fails:?}", sel.join(" "), fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn every_exp_side_check_00_finals_shift_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["finals_shift"]);
}

#[test]
fn every_exp_side_check_01_commit_expblock_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["commit_expblock"]);
}

#[test]
fn every_exp_side_check_02_commit_smax_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["commit_smax"]);
}

#[test]
fn every_exp_side_check_03_commit_ylo_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["commit_ylo"]);
}

#[test]
fn every_exp_side_check_04_commit_yhi_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["commit_yhi"]);
}

#[test]
fn every_exp_side_check_05_leafq_lo_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["leafq_lo_all", "leafq_lo_rep1"]);
}

#[test]
fn every_exp_side_check_06_tab_rep1_g3_root_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["leafp_tab_rep1", "g3_tab_root"]);
}

#[test]
fn every_exp_side_check_07_g3_wit_root_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["g3_wit_root"]);
}

#[test]
fn every_exp_side_check_08_a_x7_fit_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["a_x7_fit"]);
}

#[test]
fn every_exp_side_check_09_a_adj_ip_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["a_adj_ip"]);
}

#[test]
fn every_exp_side_check_10_a_adj_commit_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["a_adj_commit"]);
}

#[test]
fn every_exp_side_check_11_bz_hi_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["bz_hi"]);
}

#[test]
fn every_exp_side_check_12_smax_commit_refuses_its_forger_and_its_kill_holds() {
    cov_slice(&["smax_commit"]);
}

/// The same classes at the production exp config (EXPC-tie: f 21, LB 25,
/// HB 19) and, under `FASR_D2_PROD`, RT 24, 1 class per box test (the
/// former full_layer_expc_coverage). Each k = 2 only class shares a test
/// with a neighbour, so the test has a FORGERY line at k = 3 too.
fn cov(sel: &[&str]) {
    let (q, _) = expc_tie();
    let fails = exp_side_sel(&q, &[mats_selector(&q, 0)], Some((sel, COV_KEYS)));
    println!("FULL EXPC COVERAGE {} RESULT fails={} {fails:?}", sel.join(" "), fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

case_tests!(COV_KEYS, cov, [
    full_layer_expc_coverage_00_finals_shift => ["finals_shift"],
    full_layer_expc_coverage_01_commit_expblock => ["commit_expblock"],
    full_layer_expc_coverage_02_commit_smax => ["commit_smax"],
    full_layer_expc_coverage_03_commit_ylo => ["commit_ylo"],
    full_layer_expc_coverage_04_commit_yhi => ["commit_yhi"],
    full_layer_expc_coverage_05_leafq_lo => ["leafq_lo_all", "leafq_lo_rep1"],
    full_layer_expc_coverage_06_tab_rep1_g3_root => ["leafp_tab_rep1", "g3_tab_root"],
    full_layer_expc_coverage_07_g3_wit_root => ["g3_wit_root"],
    full_layer_expc_coverage_08_a_x7_fit => ["a_x7_fit"],
    full_layer_expc_coverage_09_a_adj_ip => ["a_adj_ip"],
    full_layer_expc_coverage_10_a_adj_commit => ["a_adj_commit"],
    full_layer_expc_coverage_11_bz_hi => ["bz_hi"],
    full_layer_expc_coverage_12_smax_commit => ["smax_commit"],
]);

/// The coverage table equals the class list on the D2 toy slice.
#[test]
fn the_coverage_case_table_equals_its_class_list() {
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let all: Vec<&str> = classes(&s).iter().map(|c| c.key).collect();
    assert_eq!(all, COV_KEYS);
}
