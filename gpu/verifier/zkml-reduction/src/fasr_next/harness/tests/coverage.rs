//! Site coverage of the cast side: one forger per verifier check that no
//! other class reaches first (the FT leaf ties and layer relation, the
//! repetition equalities, the cast LS identity, the cast and requant DS
//! finals with fitted rounds, the stack, code, M_R and Y openings, the X7 IP
//! final and slot combine), each with its kill (the site off) and an honest
//! twin, at k = 2 and k = 3 (the repetition checks: k = 2).

use super::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::UnitKind;

fn verdict(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(s) => format!("REJECTED at {s:?}"),
    }
}

/// One cast-side class at field `C`: the forgery, then its kill (the site
/// off: each class here has the site as its only defence, so it accepts).
fn class<C: ChallengeField>(
    name: &str,
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    cheat: Cheat,
    site: Site,
) -> bool {
    let k = C::DEGREE;
    let r = run_full::<C>(st, wits, rws, cheat, None).0;
    let ok = r == Err(Some(site));
    println!(
        "FORGERY cov {name} (k = {k}): {} (expected: {site:?}){}",
        verdict(&r),
        if ok { "" } else { " WRONG SITE" }
    );
    let kr = {
        let _off = mutate(site);
        run_full::<C>(st, wits, rws, cheat, None).0
    };
    let okk = kr == Ok(());
    println!(
        "KILL cov {name} (k = {k}), {site:?} off: {} [{}]",
        if okk { "the layer accepts (the only defence)" } else { "UNEXPECTED" },
        verdict(&kr).replace("REJECTED", "refused")
    );
    ok && okk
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

/// Units of `cast_side`: the honest layer, each forger class (4 more at k = 2:
/// the repetition checks) and the 2 requant classes. 1 test runs 1 unit.
fn cast_side_units(degree: usize) -> usize {
    if degree == 2 { 22 } else { 18 }
}

/// The cast-side classes at field `C` (only unit `only` when given); returns
/// the names that failed.
fn cast_side<C: ChallengeField>(only: Option<usize>) -> Vec<String> {
    let want = |u: usize| only.map_or(true, |o| o == u);
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    let (a, b) = (sat22(), nonsat22());
    let st = layer(vec![a.clone(), b.clone()]);
    let ty = st.casts[1].p.q.ty;
    let honest = vec![wit(&a, &[5, -9, 1 << 33], &[]), wit(&b, &[126_976, -1], &[])];
    let mut fails = Vec::new();
    println!(
        "CONFIG cov cast layer (k = {}): RT {}, qb {}, dmb {}, fp8 f 22 (sat and non-sat), requant D up to 2^dmb",
        C::DEGREE,
        st.rt,
        qb_t(),
        dmb_t()
    );
    if want(0) {
        let hr = run_g::<C>(&st, &honest, Cheat::default(), None);
        println!("HONEST cov cast layer (k = {}): {}", C::DEGREE, verdict(&hr));
        if hr != Ok(()) {
            fails.push("honest".to_string());
        }
    }
    // A range forgery: w = T + 1 claimed +max at a non-saturable site.
    let t = t22();
    let wr = vec![wit(&a, &[5], &[]), wit(&b, &[t + 1], &[(0, 0x7F)])];
    // A code forgery: c = 0x0F committed, legs and Y1 from row 0x10.
    let mut fw = wit(&b, &[126_976], &[(0, 0x0F)]);
    let mut lc = fw.codes.clone();
    lc[0] = 0x10;
    fw.leg_codes = Some(lc);
    let wl = vec![wit(&a, &[5], &[]), fw];
    let ch = |f: &dyn Fn(&mut Cheat)| {
        let mut c = Cheat::default();
        f(&mut c);
        c
    };
    let rw0 = Tree::RangeWit {
        inst: 1,
        leg: 0,
        limb: 0,
        rep: 0,
    };
    let mut cases: Vec<(&str, &[CastWitness], Cheat, Site)> = vec![
        (
            "G3 range-witness root lie, every layer fitted, p moved (w = T + 1)",
            &wr,
            ch(&|c| c.ft = ft(rw0, true, false, false)),
            Site::RangeLeafP,
        ),
        (
            "G3 range-table root lie, every layer fitted, q moved (w = T + 1)",
            &wr,
            ch(&|c| c.ft = ft(Tree::RangeTab { rep: 0 }, true, false, true)),
            Site::RangeTabLeafQ,
        ),
        (
            "LS-2 Y1 pushed from the legs' row 0x10, code 0x0F committed",
            &wl,
            ch(&|c| c.y1_from_legs = true),
            Site::LsIdentity,
        ),
        (
            "G3 code-witness root lie on the LS-2 forgery, p moved",
            &wl,
            ch(&|c| {
                c.y1_from_legs = true;
                c.ft = ft(Tree::CodeWit { inst: 1, rep: 0 }, true, false, false);
            }),
            Site::CodeLeafP,
        ),
        (
            "G3 Y-table root lie on the LS-2 forgery, q moved",
            &wl,
            ch(&|c| {
                c.y1_from_legs = true;
                c.ft = ft(Tree::YTab { ty, rep: 0 }, true, false, true);
            }),
            Site::YTabLeafQ,
        ),
        (
            "legs from row 0x10, code 0x0F committed, X7 IP DS fitted",
            &wl,
            ch(&|c| c.ip_fit = true),
            Site::IpFinal,
        ),
        (
            "w = T + 1 claimed +max, range trees hold in-range stand-ins, cast DS fitted",
            &wr,
            ch(&|c| c.range_fit = Some((UnitKind::Cast, 1, false))),
            Site::CastFinal,
        ),
        (
            "w = T + 1 claimed +max, stand-ins, cast DS fitted, last committed limb final solved",
            &wr,
            ch(&|c| c.range_fit = Some((UnitKind::Cast, 1, true))),
            Site::CastOpen,
        ),
        (
            "G1 range-witness root lie in every repetition, every layer honest (w = T + 1)",
            &wr,
            ch(&|c| {
                c.ft = Some(FtCheat {
                    honest_layers: true,
                    ..ft(rw0, true, false, false).unwrap()
                })
            }),
            Site::FtLayerRelation,
        ),
        (
            "w = T + 1 claimed +max, range-table M solved after gamma_R (M_R honest)",
            &wr,
            ch(&|c| c.mr_solve = true),
            Site::MrOpen,
        ),
        (
            "C_n holds code 0x0F for w = 126976 (true 0x10), the LS keeps 0x10",
            &honest[..],
            ch(&|c| c.code_commit = Some((1, 0, 0x0F))),
            Site::CodeOpen,
        ),
        (
            "LS-2, committed Y1 from the legs' row 0x10, Y-table trees from the codes",
            &wl,
            ch(&|c| {
                c.y1_from_legs = true;
                c.ytab_codes = true;
            }),
            Site::YTabLeafP,
        ),
        (
            "LS-2, committed Y1 from row 0x10, Y-table trees and Y values at zeta from the codes",
            &wl,
            ch(&|c| {
                c.y1_from_legs = true;
                c.ytab_codes = true;
                c.yzeta_codes = true;
            }),
            Site::YOpen,
        ),
        (
            "LS-2, X7 IP DS and finals from the legs' Y1, slot values from the commitment",
            &wl,
            ch(&|c| c.ip_legs = 1),
            Site::IpSlotCombine,
        ),
        (
            "LS-2, X7 IP DS, finals and slot values from the legs' Y1 (Y opened at the IP end)",
            &wl,
            ch(&|c| c.ip_legs = 2),
            Site::YOpen,
        ),
    ];
    if reps == 2 {
        cases.extend([
            (
                "range-witness leaf q moved in repetition 2 only",
                &honest[..],
                ch(&|c| c.ft = ft(tree_rep(rw0, 1), false, false, true)),
                Site::RangeRepsEqual,
            ),
            (
                "code-witness leaf q moved in repetition 1 only",
                &honest[..],
                ch(&|c| c.ft = ft(Tree::CodeWit { inst: 1, rep: 0 }, false, false, true)),
                Site::CodeRepsEqual,
            ),
            (
                "Y-table leaf p moved in repetition 2 only",
                &honest[..],
                ch(&|c| c.ft = ft(Tree::YTab { ty, rep: 1 }, false, false, false)),
                Site::YTabRepsEqual,
            ),
            (
                "range-table leaf p moved in repetition 1 only",
                &honest[..],
                ch(&|c| c.ft = ft(Tree::RangeTab { rep: 0 }, false, false, false)),
                Site::RangeTabRepsEqual,
            ),
        ]);
    }
    let n_cases = cases.len();
    assert_eq!(1 + n_cases + 2, cast_side_units(C::DEGREE), "every cast-side class has its test");
    for (ci, (name, w, cheat, site)) in cases.into_iter().enumerate() {
        if !want(1 + ci) {
            continue;
        }
        if !class::<C>(name, &st, w, &[], cheat, site) {
            fails.push(name.to_string());
        }
    }
    // Requant: q = 0 for z = -4, D = 7 (true -1); its B' leg is negative.
    let ri = req4();
    let sr = layer_r(vec![a.clone()], vec![ri.clone()], 0);
    let wa = vec![wit(&a, &[5], &[])];
    let rq = vec![rwit(&ri, &req4_z(), &[(6, 1, 0)])];
    for (qi, (name, solve, site)) in [
        ("q = 0 for z = -4, D = 7, requant range trees hold stand-ins, Q DS fitted", false, Site::ReqFinal),
        ("q = 0 for z = -4, D = 7, stand-ins, Q DS fitted, final A'_lo solved", true, Site::ReqOpen),
    ]
    .into_iter()
    .enumerate()
    {
        if !want(1 + n_cases + qi) {
            continue;
        }
        let cheat = ch(&|c| c.range_fit = Some((UnitKind::Req, 0, solve)));
        if !class::<C>(name, &sr, &wa, &rq, cheat, site) {
            fails.push(name.to_string());
        }
    }
    fails
}

/// Split by field and unit (the former whole-field tests ran every unit in
/// 1 thread for an hour); `cast_side_units` checks that no unit is dropped.
fn cast_side_unit<C: ChallengeField>(u: usize) {
    let fails = cast_side::<C>(Some(u));
    println!("COVERAGE cast side unit {u} RESULT k = {} fails={} {fails:?}", C::DEGREE, fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn cast_side_k2_unit_00_honest_layer() {
    cast_side_unit::<Goldilocks2>(0);
}

#[test]
fn cast_side_k2_unit_01_g3_range_witness_root_lie() {
    cast_side_unit::<Goldilocks2>(1);
}

#[test]
fn cast_side_k2_unit_02_g3_range_table_root_lie() {
    cast_side_unit::<Goldilocks2>(2);
}

#[test]
fn cast_side_k2_unit_03_ls2_y1_from_the_legs() {
    cast_side_unit::<Goldilocks2>(3);
}

#[test]
fn cast_side_k2_unit_04_g3_code_witness_root_lie() {
    cast_side_unit::<Goldilocks2>(4);
}

#[test]
fn cast_side_k2_unit_05_g3_y_table_root_lie() {
    cast_side_unit::<Goldilocks2>(5);
}

#[test]
fn cast_side_k2_unit_06_x7_ip_ds_fitted() {
    cast_side_unit::<Goldilocks2>(6);
}

#[test]
fn cast_side_k2_unit_07_range_standins_cast_ds_fitted() {
    cast_side_unit::<Goldilocks2>(7);
}

#[test]
fn cast_side_k2_unit_08_range_standins_last_limb_solved() {
    cast_side_unit::<Goldilocks2>(8);
}

#[test]
fn cast_side_k2_unit_09_g1_range_witness_every_layer_honest() {
    cast_side_unit::<Goldilocks2>(9);
}

#[test]
fn cast_side_k2_unit_10_range_table_m_solved_after_gamma_r() {
    cast_side_unit::<Goldilocks2>(10);
}

#[test]
fn cast_side_k2_unit_11_code_commit_0f_ls_keeps_10() {
    cast_side_unit::<Goldilocks2>(11);
}

#[test]
fn cast_side_k2_unit_12_ls2_ytab_trees_from_the_codes() {
    cast_side_unit::<Goldilocks2>(12);
}

#[test]
fn cast_side_k2_unit_13_ls2_ytab_trees_and_y_at_zeta_from_the_codes() {
    cast_side_unit::<Goldilocks2>(13);
}

#[test]
fn cast_side_k2_unit_14_ls2_ip_ds_and_finals_from_the_legs() {
    cast_side_unit::<Goldilocks2>(14);
}

#[test]
fn cast_side_k2_unit_15_ls2_ip_ds_finals_and_slots_from_the_legs() {
    cast_side_unit::<Goldilocks2>(15);
}

#[test]
fn cast_side_k2_unit_16_range_witness_leaf_q_in_rep_2() {
    cast_side_unit::<Goldilocks2>(16);
}

#[test]
fn cast_side_k2_unit_17_code_witness_leaf_q_in_rep_1() {
    cast_side_unit::<Goldilocks2>(17);
}

#[test]
fn cast_side_k2_unit_18_y_table_leaf_p_in_rep_2() {
    cast_side_unit::<Goldilocks2>(18);
}

#[test]
fn cast_side_k2_unit_19_range_table_leaf_p_in_rep_1() {
    cast_side_unit::<Goldilocks2>(19);
}

#[test]
fn cast_side_k2_unit_20_requant_q_ds_fitted() {
    cast_side_unit::<Goldilocks2>(20);
}

#[test]
fn cast_side_k2_unit_21_requant_q_ds_fitted_last_limb_solved() {
    cast_side_unit::<Goldilocks2>(21);
}

#[test]
fn cast_side_k3_unit_00_honest_layer() {
    cast_side_unit::<Gl3>(0);
}

#[test]
fn cast_side_k3_unit_01_g3_range_witness_root_lie() {
    cast_side_unit::<Gl3>(1);
}

#[test]
fn cast_side_k3_unit_02_g3_range_table_root_lie() {
    cast_side_unit::<Gl3>(2);
}

#[test]
fn cast_side_k3_unit_03_ls2_y1_from_the_legs() {
    cast_side_unit::<Gl3>(3);
}

#[test]
fn cast_side_k3_unit_04_g3_code_witness_root_lie() {
    cast_side_unit::<Gl3>(4);
}

#[test]
fn cast_side_k3_unit_05_g3_y_table_root_lie() {
    cast_side_unit::<Gl3>(5);
}

#[test]
fn cast_side_k3_unit_06_x7_ip_ds_fitted() {
    cast_side_unit::<Gl3>(6);
}

#[test]
fn cast_side_k3_unit_07_range_standins_cast_ds_fitted() {
    cast_side_unit::<Gl3>(7);
}

#[test]
fn cast_side_k3_unit_08_range_standins_last_limb_solved() {
    cast_side_unit::<Gl3>(8);
}

#[test]
fn cast_side_k3_unit_09_g1_range_witness_every_layer_honest() {
    cast_side_unit::<Gl3>(9);
}

#[test]
fn cast_side_k3_unit_10_range_table_m_solved_after_gamma_r() {
    cast_side_unit::<Gl3>(10);
}

#[test]
fn cast_side_k3_unit_11_code_commit_0f_ls_keeps_10() {
    cast_side_unit::<Gl3>(11);
}

#[test]
fn cast_side_k3_unit_12_ls2_ytab_trees_from_the_codes() {
    cast_side_unit::<Gl3>(12);
}

#[test]
fn cast_side_k3_unit_13_ls2_ytab_trees_and_y_at_zeta_from_the_codes() {
    cast_side_unit::<Gl3>(13);
}

#[test]
fn cast_side_k3_unit_14_ls2_ip_ds_and_finals_from_the_legs() {
    cast_side_unit::<Gl3>(14);
}

#[test]
fn cast_side_k3_unit_15_ls2_ip_ds_finals_and_slots_from_the_legs() {
    cast_side_unit::<Gl3>(15);
}

#[test]
fn cast_side_k3_unit_16_requant_q_ds_fitted() {
    cast_side_unit::<Gl3>(16);
}

#[test]
fn cast_side_k3_unit_17_requant_q_ds_fitted_last_limb_solved() {
    cast_side_unit::<Gl3>(17);
}

/// LS-1 (fasr-arith 4): with `ls/batch` known before the `Y` roots, a forger
/// moves `Y1 + D`, `Y2 - (beta1 / beta2) D` and meets a cast claim raised by
/// 5 / 2^f (a false output value) with the LS identity and X7 intact. The
/// verifier of this build must refuse it. A scratch mutant that draws
/// `ls/batch` first and drops the guard's `ls/batch` rule accepts it (run
/// there with `FASR_D2_MUTANT=ls1`), and accepts the same order with no lie.
#[test]
fn ls1_forger_needs_beta_after_the_y_roots() {
    let mutant = std::env::var("FASR_D2_MUTANT").is_ok_and(|v| v == "ls1");
    let (a, b) = (sat22(), nonsat22());
    let st = layer(vec![a.clone(), b.clone()]);
    let honest = vec![wit(&a, &[5, -9, 1 << 33], &[]), wit(&b, &[126_976, -1], &[])];
    let mut fails = Vec::new();
    for (name, delta) in [("ls/batch before the Y roots, no lie", 0u64), ("LS-1 claim + 5 / 2^f met through Y", 5)] {
        let cheat = Cheat {
            ls1: Some((1, delta)),
            ..Cheat::default()
        };
        for k in [2usize, 3] {
            let r = if k == 2 {
                run_g::<Goldilocks2>(&st, &honest, cheat, None)
            } else {
                run_g::<Gl3>(&st, &honest, cheat, None)
            };
            let who = if mutant { "the ls/batch-first mutant" } else { "this verifier" };
            let ok = if mutant { r == Ok(()) } else { r == Err(Some(Site::ScRoundSum)) };
            let want = if mutant { "accept" } else { "ScRoundSum" };
            println!(
                "FORGERY ls1 {name} vs {who} (k = {k}): {} (expected: {want}){}",
                verdict(&r),
                if ok { "" } else { " UNEXPECTED" }
            );
            if !ok {
                fails.push(format!("{name} k = {k}"));
            }
        }
    }
    println!("LS1 RESULT mutant={mutant} fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// "Absorb dropped" on a cast + requant layer (no exp unit) at field `C`: both
/// sides drop the params and claim frames of one unit, so only the O-14 guard
/// sees it; refused at `TranscriptOrder`, and with that site off accepted.
fn dropped_cast_or_requant_frame_pair<C: ChallengeField>(k: usize) {
    use crate::fasr_next::site::{UnitKind, set_drop};
    let a = sat22();
    let b = nonsat22();
    let ri = req4();
    let st = layer_r(vec![a.clone(), b.clone()], vec![ri.clone()], 0);
    let w = vec![wit(&a, &[5, -9], &[]), wit(&b, &[126_976, -1], &[])];
    let rws = vec![rwit(&ri, &req4_z(), &[])];
    let mut fails = Vec::new();
    for (kind, idx) in [(UnitKind::Cast, 0), (UnitKind::Cast, 1), (UnitKind::Req, 0)] {
        set_drop(Some((kind, idx)));
        let mut fp = run_full_prove::<C>(&st, &w, &rws, Cheat::default());
        let r = fp.verify(None).0;
        let kr = {
            let _off = mutate(Site::TranscriptOrder);
            fp.verify(None).0
        };
        set_drop(None);
        let name = format!("absorb dropped: params and claim of {kind:?} unit {idx} on both sides");
        let ok = r == Err(Some(Site::TranscriptOrder)) && kr == Ok(());
        println!(
            "FORGERY cov {name} (k = {k}): {} (expected: TranscriptOrder){}",
            verdict(&r),
            if r == Err(Some(Site::TranscriptOrder)) { "" } else { " WRONG SITE" }
        );
        println!(
            "KILL cov {name} (k = {k}), TranscriptOrder off: {} [{}]",
            if kr == Ok(()) { "the layer accepts (the only defence)" } else { "UNEXPECTED" },
            verdict(&kr).replace("REJECTED", "refused")
        );
        if !ok {
            fails.push(format!("{name} k = {k}"));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn a_dropped_cast_or_requant_frame_pair_is_refused_by_the_guard_k2() {
    dropped_cast_or_requant_frame_pair::<Goldilocks2>(2);
}

#[test]
fn a_dropped_cast_or_requant_frame_pair_is_refused_by_the_guard_k3() {
    dropped_cast_or_requant_frame_pair::<Gl3>(3);
}
