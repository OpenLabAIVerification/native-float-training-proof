//! LLCALL: the Record finish's lin list built from the verifier's own closings
//! (`part_f_layer_lin`) on toy 0xF4 layers of the CLR67 batch units. Each
//! refusal has its honest control and a nonzero count.

use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::skel::v4v::{bind_port_closings, bind_port_closings_with, layer_lin_policy, part_f_layer_lin, part_f_layer_lin_with_claims, LayerLin};

fn cs() -> Vec<Commitment> {
    vec![Commitment { root: [1; 32], log_n: LN, log_m: 0, layer: LAYER, oracle: mp::ORACLE_LAYER_MAIN, mode: MODE_H1K3E }]
}

/// A 0xF4 layer of 2 class A batch units, both finals clear (folded).
fn open_a2() {
    open_as(2, None, (vec!["x_batch", "n1_batch"], vec!["batch", "batch"]));
    unit_batch("x_batch", Some(PE::zero()), 101).expect("honest unit 0");
    unit_batch("n1_batch", Some(PE::zero()), 151).expect("honest unit 1");
}

fn derive() -> Option<LayerLin> {
    part_f_layer_lin(true, 7, LAYER, &cs()).expect("derive")
}

/// The Record branch with a list (bind, then the copy-tie checks that run
/// before the opening). Ok(claims bound).
fn record(l: &LayerLin) -> Result<usize, String> {
    use crate::fasr_next::msc as m;
    use crate::goldilocks::Goldilocks3 as G3;
    let (d, items, n) = l;
    let d = cv::verify::canonical_lin(d);
    bind_port_closings(LAYER, &cs(), &d, items).map_err(|e| e.why)?;
    let slot = m::layer_slot(LN).ok_or("slot")?;
    let g = m::groups_from_items(slot, items).ok_or("copy tie: groups")?;
    let w = d.iter().map(m::from_vf::<G3>).collect::<Option<Vec<_>>>().ok_or("limbs")?;
    m::check_forms_in(m::OpeningKind::Layer, &w).ok_or("lin form")?;
    m::check_copy_tie(slot, &g, &w).ok_or("copy tie: read counts")?;
    m::check_layer_count(3 + d.len() as u64, d.len(), *n).ok_or("n_lin")?;
    Ok(d.len())
}

fn run(edit: impl FnOnce(&mut LayerLin)) -> Result<usize, String> {
    open_a2();
    let mut l = derive().expect("a list");
    edit(&mut l);
    let r = record(&l);
    shut();
    r
}

#[test]
fn llcall_honest_part_f_layer_gets_its_list_and_binds() {
    open_a2();
    let got = derive();
    // the finish's policy on what the caller set (no list: the part F refusal)
    let p = layer_lin_policy(true, 7, got.is_some()).map_err(|e| e.why);
    let r = got.as_ref().map(record);
    shut();
    assert_eq!(p, Ok(()), "part F layer has its lin list");
    let l = got.expect("a list");
    assert_eq!(r, Some(Ok(2)), "2 sigma claims bound");
    assert_eq!(l.2, 2, "n_lin: 2 public units, 0 residual finals");
    let n_blk = l.1.iter().filter(|i| i.kind == TieKind::Block).count();
    let n_sc = l.1.iter().filter(|i| i.kind == TieKind::Scalar).count();
    assert_eq!((n_blk, n_sc), (6, 2), "3 round blocks per unit, 1 scalar group per folded final");
}

/// `bind_port_closings_with` the closing claims that `part_f_layer_lin_with_claims` kept
/// has the verdict it has without: honest, dropped claim, changed claim, dropped
/// group, and a memo of other closings (it is not read).
#[test]
fn llcall_the_kept_closing_claims_give_the_verdict_of_a_fresh_call() {
    let bind = |kept: bool, edit: &dyn Fn(&mut LayerLin)| -> Result<(), String> {
        open_a2();
        let (mut l, m) = part_f_layer_lin_with_claims(true, 7, LAYER, &cs()).expect("derive").expect("a list");
        edit(&mut l);
        let d = cv::verify::canonical_lin(&l.0);
        let r = bind_port_closings_with(LAYER, &cs(), &d, &l.1, kept.then_some(m)).map_err(|e| e.why);
        shut();
        r
    };
    let none: &dyn Fn(&mut LayerLin) = &|_| ();
    let drop1: &dyn Fn(&mut LayerLin) = &|l| {
        l.0.remove(1);
    };
    let change: &dyn Fn(&mut LayerLin) = &|l| l.0[0].value = l.0[0].value + gf::E::ONE;
    let blocks: &dyn Fn(&mut LayerLin) = &|l| {
        let i = l.1.iter().position(|x| x.kind == TieKind::Block).expect("a block");
        l.1.remove(i);
    };
    assert_eq!(bind(true, none), Ok(()), "control, memo kept");
    assert_eq!(bind(false, none), Ok(()), "control, no memo");
    for (what, e) in [("dropped claim", drop1), ("changed claim", change), ("dropped group", blocks)] {
        let (a, b) = (bind(true, e), bind(false, e));
        assert!(a.is_err(), "{what}: refused with the memo");
        assert_eq!(a, b, "{what}: the same refusal text with and without the memo");
    }
    // a memo made from other closings is not read: the call makes its own and binds
    open_a2();
    let (l, mut m) = part_f_layer_lin_with_claims(true, 7, LAYER, &cs()).expect("derive").expect("a list");
    m.1[0].sigma = m.1[0].sigma + PE::one();
    let d = cv::verify::canonical_lin(&l.0);
    let r = bind_port_closings_with(LAYER, &cs(), &d, &l.1, Some(m)).map_err(|e| e.why);
    shut();
    assert_eq!(r, Ok(()), "a memo that differs from the closings is not read");
}

/// The 2 forms of the Part F lin list return the same value: `part_f_layer_lin` (the text of
/// 7035e063: the Record arm of the verifier of record) and `part_f_layer_lin_with_claims` (the
/// claims-keeping twin that the door verifier runs). On the honest closings of the toy layer and on
/// 13 planted tampers of them, and on the 4 gates that give no list: the same list or the same
/// refusal (site and text); the memo the twin keeps is the layer's own `(log_n, closings, claims)`;
/// and `bind_port_closings_with` with the own memo, a stale memo (the honest closings while others
/// are planted), the memo of another layer (the same closings under layer + 1) and a memo of another
/// `log_n` gives the verdict of `bind_port_closings` (the base text) in every case.
#[test]
fn llcall_the_two_part_f_forms_return_equal_lists_and_a_memo_never_changes_a_bind() {
    type Edit = Box<dyn Fn(&mut Vec<mp::Closing>)>;
    let one = PE::one();
    let edits: Vec<(&str, Edit)> = vec![
        ("honest", Box::new(|_| ())),
        ("sigma + 1", Box::new(move |c| c[0].sigma = c[0].sigma + one)),
        ("kappas pop", Box::new(|c| { c[0].kappas.pop(); })),
        ("finals pop", Box::new(|c| { c[0].finals.pop(); })),
        ("point pop", Box::new(|c| { c[0].point.pop(); })),
        ("degs cleared", Box::new(|c| c[0].degs.clear())),
        ("degree 9", Box::new(|c| c[0].degs.iter_mut().for_each(|d| *d = 9))),
        ("clear dropped", Box::new(|c| c[0].clear[0] = None)),
        ("clear and bound", Box::new(|c| c[0].bound[0] = true)),
        ("edge out of range", Box::new(move |c| c[0].edges.push((9, 0, one)))),
        ("fold zero", Box::new(|c| c[0].fold = PE::zero())),
        ("closing twice", Box::new(|c| { let x = c[0].clone(); c.push(x); })),
        ("closing dropped", Box::new(|c| { c.pop(); })),
        ("layer none", Box::new(|c| c[1].layer = None)),
    ];
    let enc = |cc: &mp::ClosingClaims| -> Vec<(u32, Vec<u8>)> { cc.lin.iter().map(|(l, x)| (*l, x.canonical().encode())).collect() };
    let memo_of = |cl: &[mp::Closing], n: u32| mp::closing_claims(n, cl).ok().map(|cc| (n, cl.to_vec(), cc));
    let plant = |cl: &[mp::Closing]| {
        open_a2();
        mp::take_layer_closings(LAYER);
        mp::first_forms::plant_closings(cl.to_vec());
    };
    open_a2();
    let honest = mp::layer_closings(LAYER);
    shut();
    assert_eq!(honest.len(), 2);
    let other_layer: Vec<mp::Closing> = honest.iter().cloned().map(|mut c| { c.layer = Some(LAYER + 1); c }).collect();
    let (mut n_list, mut n_refused, mut n_none, mut n_arms) = (0usize, 0usize, 0usize, 0usize);
    // the 4 gates that give no list, then the tampers
    let gates: [(&str, bool, u8, u32, Vec<Commitment>); 4] = [
        ("not part F", false, 7, LAYER, cs()),
        ("not mode 7", true, 3, LAYER, cs()),
        ("another layer", true, 7, LAYER + 1, cs()),
        ("no oracle 1", true, 7, LAYER, vec![]),
    ];
    for (what, pf, mode, l, c) in &gates {
        plant(&honest);
        let (a, b) = (part_f_layer_lin(*pf, *mode, *l, c), part_f_layer_lin_with_claims(*pf, *mode, *l, c));
        shut();
        assert!(matches!((&a, &b), (Ok(None), Ok(None))), "{what}: both forms give no list: {:?}", a.as_ref().map(|x| x.is_some()));
        n_none += 1;
    }
    for (what, e) in &edits {
        let mut cl = honest.clone();
        e(&mut cl);
        plant(&cl);
        let kept = mp::layer_closings(LAYER);
        let base = part_f_layer_lin(true, 7, LAYER, &cs());
        let twin = part_f_layer_lin_with_claims(true, 7, LAYER, &cs());
        assert_eq!(mp::layer_closings(LAYER), kept, "{what}: the closings are left as they were");
        shut();
        match (&base, &twin) {
            (Ok(Some(a)), Ok(Some((b, m)))) => {
                assert_eq!(a, b, "{what}: the same list");
                assert_eq!((m.0, &m.1), (LN, &kept), "{what}: the memo holds the layer's log_n and closings");
                let fresh = mp::closing_claims(LN, &kept).expect("claims of the kept closings");
                assert_eq!(enc(&m.2), enc(&fresh), "{what}: the memo holds the claims of a fresh call");
                assert_eq!((&m.2.finals, &m.2.bound, &m.2.folded), (&fresh.finals, &fresh.bound, &fresh.folded), "{what}: finals, bound, folded");
                n_list += 1;
                // the bind: no memo (the base text) against 4 memos
                let d = cv::verify::canonical_lin(&a.0);
                let bind = |memo: Option<mp::ClosingMemo>| {
                    plant(&cl);
                    let r = match memo {
                        None => bind_port_closings(LAYER, &cs(), &d, &a.1),
                        Some(m) => bind_port_closings_with(LAYER, &cs(), &d, &a.1, Some(m)),
                    };
                    shut();
                    r
                };
                let r0 = bind(None);
                for (arm, m) in [
                    ("own memo", memo_of(&kept, LN)),
                    ("stale memo of the honest closings", memo_of(&honest, LN)),
                    ("memo of another layer", memo_of(&other_layer, LN)),
                    ("memo of another log_n", memo_of(&kept, LN + 1)),
                ] {
                    if let Some(m) = m {
                        assert_eq!(bind(Some(m)), r0, "{what}: {arm} gives the verdict of the base text");
                        n_arms += 1;
                    }
                }
            }
            (Ok(None), Ok(None)) => n_none += 1,
            (Err(a), Err(b)) => {
                assert_eq!(a, b, "{what}: the same refusal site and text");
                n_refused += 1;
            }
            _ => panic!("{what}: the 2 forms differ in kind: base {:?}, twin {:?}", base.as_ref().map(|x| x.is_some()), twin.as_ref().map(|x| x.is_some())),
        }
    }
    eprintln!("LLCALL2 lists {n_list} refused {n_refused} none {n_none} bind arms {n_arms}");
    assert!(n_list >= 4 && n_refused >= 4 && n_none == 4 && n_arms >= 12, "lists {n_list} refused {n_refused} none {n_none} arms {n_arms}");
}

#[test]
fn llcall_gates_and_peek() {
    open_a2();
    assert!(part_f_layer_lin(false, 7, LAYER, &cs()).expect("v4").is_none(), "v4 private keeps its path");
    assert!(part_f_layer_lin(true, 3, LAYER, &cs()).expect("mode").is_none(), "not mode 7");
    assert!(part_f_layer_lin(true, 7, LAYER + 1, &cs()).expect("other").is_none(), "no closings");
    let a = derive().expect("a list");
    let b = derive().expect("the peek leaves the closings");
    assert_eq!(mp::leftover_closings(), 2);
    shut();
    assert_eq!(a, b);
}

#[test]
fn llcall_dropped_claim_is_refused_by_name() {
    assert_eq!(run(|_| ()), Ok(2), "control");
    let e = run(|l| {
        l.0.remove(1);
    })
    .expect_err("1 sigma claim dropped");
    assert!(e.contains(mp::NAME_CLOSING_DROPPED), "{e}");
}

#[test]
fn llcall_changed_claim_is_refused_by_name() {
    assert_eq!(run(|_| ()), Ok(2), "control");
    let e = run(|l| l.0[0].value = l.0[0].value + gf::E::ONE).expect_err("1 sigma claim changed");
    assert!(e.contains(mp::NAME_CLOSING_DROPPED), "{e}");
}

#[test]
fn llcall_dropped_block_group_is_refused_by_name() {
    assert_eq!(run(|_| ()), Ok(2), "control");
    let e = run(|l| {
        let i = l.1.iter().position(|x| x.kind == TieKind::Block).expect("a block");
        l.1.remove(i);
    })
    .expect_err("1 round block group dropped");
    assert!(e.contains(mp::NAME_CLOSING_ITEM), "{e}");
}

#[test]
fn llcall_residual_final_stays_refused_by_name() {
    open_as(1, None, (vec!["x_batch", "free"], vec!["batch", "batch"]));
    unit_batch("x_batch", Some(PE::zero()), 101).expect("unit 0");
    unit_batch("batch", None, 404).expect("unit 1");
    let l = derive().expect("a list");
    let r = record(&l);
    shut();
    assert_eq!((l.0.len(), l.2), (2, 3), "2 sigma claims, n_lin 3 with 1 residual");
    let e = r.expect_err("a residual final has no claim the verifier can build");
    assert!(e.contains(mp::NAME_FINAL_NO_CONSUMER), "{e}");
}
