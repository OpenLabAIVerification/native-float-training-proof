//! Q22 frac-order screen at statement version 4 (site `ReqFracOrder`): a
//! requant head with `out_frac < num_frac` is refused by name before any
//! challenge, by the composed slice and by the staged verifier's statement
//! screen (`LayerV::p2`). The forged rows use the field-inverse alias of
//! `z = num 2^(out_frac - num_frac)`; with the site disabled each one is
//! ACCEPTED by the composed slice (the paired kill). The tier B av row
//! (avn 28 over v_s 22) is the other direction and is not closed here.

use super::*;
use crate::cast_exact_ref::{CastSpec, requant_ref, to_field};
use crate::fasr_next::cast_exact::LayerV;
use crate::fasr_next::field::{gl3::Gl3, lift_centred};
use crate::fasr_next::mlph::MlpH;
use crate::skel::b1p::B1Layer;
use ark_ff::Field;

const NC_H: usize = 3;

type Slice = (LayerStmt, Vec<CastWitness>, Vec<ReqWitness>, B1Sim);

/// 4 blocks of 8 `mlp.h` cells, block maxima `400 2^f_b` (the v4sites form).
fn h_ints() -> Vec<i128> {
    let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
    let mut v = vec![0i128; 4 << NC_H];
    for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
        let m = 400i128 << f;
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC_H) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

/// A version-4 slice: the form B1 `mlp.h` and 1 requant head at the
/// production widths (RT 24, qb 31, dmb 32), its witness from integer `z`.
fn slice(out_frac: u32, num_frac: u32, d: Vec<u64>, z: &[i128]) -> Slice {
    let b1 = B1Layer::build(CastSpec::OCP448, NC_H, &h_ints()).expect("honest B1");
    let (f_lo, f) = (b1.f_lo(), b1.f());
    let h = CastInst::mlp_h_v4(0, 5, 37, f_lo, f, MlpH::for_b1(37, NC_H as u32, f_lo, f).unwrap());
    let hw = CastWitness {
        w: h_ints().iter().map(|&x| embed_i128(x)).collect(),
        codes: b1.index_column().iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    let p = ReqParams {
        head: 0,
        out_frac,
        num_frac,
        dmb: REQ_DMB,
        qb: REQ_QB,
        n_vars: NV,
        order: REQ_ORDER_AVN,
        form: REQ_FORM_H,
    };
    let ri = ReqInst { p, row_vars: 2, d };
    let rw = req_witness(&ri, range::RT, z, &ri.d, &|_, z, d| honest_sigma_m(z, d));
    let st = LayerStmt { version: STMT_V4, rt: range::RT, reqs: vec![ri], ..layer(vec![h]) };
    (st, vec![hw], vec![rw], b1.sim())
}

fn run_k<C: ChallengeField>(s: &Slice) -> Result<(), Option<Site>> {
    set_b1_sim(Some(s.3.clone()));
    let r = run_full::<C>(&s.0, &s.1, &s.2, Cheat::default(), None).0;
    clear_b1_sim();
    r
}

/// The refusal site and "no challenge drawn" of the slice as stated.
fn screen_k3(s: &Slice) -> (Option<Site>, bool) {
    set_b1_sim(Some(s.3.clone()));
    let r = screen_run::<Gl3>(&s.0, &s.1, &s.2, &|_, _, _| {});
    clear_b1_sim();
    r
}

/// Calls `verify_cast_layer` with empty claims so `screen` must refuse at
/// `ReqFracOrder` before its claims-length `Site::Statement` check.
fn screen_direct<C: ChallengeField>(st: &LayerStmt) -> (Option<Site>, bool) {
    let pr: LayerProof<C> = LayerProof {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    };
    let mut vch = chain_for(C::FIELD_ID, 0);
    let before = vch.digest();
    let mut oracle = Oracle::default();
    clear_reject();
    let r = verify_cast_layer(st, &[], &[], &pr, &mut vch, &mut oracle);
    assert!(r.is_none());
    (last_reject(), vch.digest() == before)
}

/// The staged verifier's statement screen (`LayerV::p2`, before P2):
/// (accepted, refusal site, no challenge drawn).
fn staged<C: ChallengeField>(st: &LayerStmt) -> (bool, Option<Site>, bool) {
    let mut vch = chain_for(C::FIELD_ID, 0);
    let before = vch.digest();
    clear_reject();
    let ok = LayerV::<C, _>::p2(st, &mut vch, &mut |_: &mut dyn FsChain| {}).is_some();
    (ok, last_reject(), vch.digest() == before)
}

fn staged_k(k: u32, st: &LayerStmt) -> (bool, Option<Site>, bool) {
    if k == 2 { staged::<E>(st) } else { staged::<Gl3>(st) }
}

/// The quotient the forger's witness carries at cell `z` and `D`.
fn q_of(z: i128, d: u64) -> i128 {
    let (sg, m) = honest_sigma_m(z, d);
    (1 - 2 * sg as i128) * m as i128
}

/// The row of `z` in a 16-cell head with 4 rows.
fn d_at(s: &Slice, x: usize) -> u64 {
    s.0.reqs[0].d[x >> 2]
}

/// Refused at the site by name at k = 2 and k = 3 with no challenge drawn,
/// and ACCEPTED at both with the site disabled (the paired kill).
fn refused_then_killed(name: &str, s: &Slice) {
    for k in [2, 3] {
        let r = if k == 2 { run_k::<E>(s) } else { run_k::<Gl3>(s) };
        println!("FORGERY q22 frac order {name} (k = {k}): {r:?}");
        assert_eq!(r, Err(Some(Site::ReqFracOrder)), "{name} k = {k}");
    }
    let (got, still) = screen_k3(s);
    println!("FORGERY q22 frac order {name} screen (k = 3): refused at {got:?}, no challenge drawn {still}");
    assert_eq!(got, Some(Site::ReqFracOrder), "{name}: the screen site");
    assert!(still, "{name}: refused before any challenge");
    for k in [2, 3] {
        let d = if k == 2 { screen_direct::<E>(&s.0) } else { screen_direct::<Gl3>(&s.0) };
        assert_eq!(d, (Some(Site::ReqFracOrder), true), "{name}: screen direct k = {k}");
    }
    for k in [2, 3] {
        let v = staged_k(k, &s.0);
        println!("FORGERY q22 frac order {name} staged (k = {k}): (accepted, site, no challenge) {v:?}");
        assert_eq!(v, (false, Some(Site::ReqFracOrder), true), "{name} staged k = {k}");
    }
    let _off = mutate(Site::ReqFracOrder);
    for k in [2, 3] {
        let r = if k == 2 { run_k::<E>(s) } else { run_k::<Gl3>(s) };
        println!("KILL q22 frac order {name} (k = {k}, site off): {r:?}");
        assert_eq!(r, Ok(()), "{name} k = {k}: the forged row is accepted with the screen off");
        let (ok, _, _) = staged_k(k, &s.0);
        println!("KILL q22 frac order {name} staged (k = {k}, site off): accepted {ok}");
        assert!(ok, "{name} staged k = {k}: the screen off passes the statement");
    }
}

#[test]
fn q22_frac_order_honest_version_4_heads_are_accepted() {
    let z: Vec<i128> = (0..16).map(|x| (x as i128 - 8) * 1001).collect();
    for (o, n) in [(20u32, 20u32), (22, 20)] {
        let s = slice(o, n, vec![6, 7, 1, 1 << 32], &z);
        for k in [2, 3] {
            let r = if k == 2 { run_k::<E>(&s) } else { run_k::<Gl3>(&s) };
            println!("HONEST q22 frac order out {o} num {n} (k = {k}): {r:?}");
            assert_eq!(r, Ok(()), "out {o} num {n} k = {k}");
            let v = staged_k(k, &s.0);
            println!("HONEST q22 frac order out {o} num {n} staged (k = {k}): {v:?}");
            assert_eq!(v, (true, None, true), "out {o} num {n} staged k = {k}");
        }
    }
}

/// k = 96: `2^-96 = -1` in Goldilocks, so `z = -num`; the real quotient
/// of `num 2^-96 / D` is 0, the forger's is `round(-num / D)`.
#[test]
fn q22_frac_order_sign_flip_row_k96_is_refused_by_name() {
    let num: Vec<i128> = (0..16).map(|x| (x as i128 + 1) * 1_000_003).collect();
    let z: Vec<i128> = num.iter().map(|&v| -v).collect();
    let inv96 = B::from(2u64).pow([96]).inverse().unwrap();
    for (&n, &zz) in num.iter().zip(&z) {
        assert_eq!(embed_i128(zz), B::from(to_field(n)) * inv96, "z is num 2^-96 in the field");
        assert!(n.abs() < 1i128 << 94, "real quotient 0");
    }
    let s = slice(20, 116, vec![6, 7, 1, 1 << 20], &z);
    let x = 8;
    let (qf, real) = (q_of(z[x], d_at(&s, x)), 0i128);
    println!("Q22 FRAC ORDER K96 cell {x}: num {} D {} q_forged {qf} q_real {real}", num[x], d_at(&s, x));
    assert_ne!(qf, real, "the forged row carries a wrong quotient");
    refused_then_killed("K96 out 20 num 116", &s);
}

/// The tier A direction example at the production widths: k = 2, num 1,
/// D = 2^31 + 1: the forger's q is -(2^31 - 1), the real quotient 0.
#[test]
fn q22_frac_order_tier_a_direction_row_k2_is_refused_by_name() {
    let inv4 = B::from(to_field(1)) * B::from(4u64).inverse().unwrap();
    let z0 = lift_centred(inv4);
    assert_eq!(z0, -((1i128 << 62) - (1 << 30)), "lift of 2^-2");
    let mut z: Vec<i128> = (0..16).map(|x| (x as i128 % 7) * 37 - 100).collect();
    z[0] = z0;
    let s = slice(20, 22, vec![(1 << 31) + 1, 7, 1, 6], &z);
    let d0 = d_at(&s, 0);
    let (qf, real) = (q_of(z0, d0), requant_ref(1, 4 * d0 as i128));
    println!("Q22 FRAC ORDER K2 cell 0: num 1 D {d0} q_forged {qf} q_real {real}");
    assert_eq!((qf, real), (-((1i128 << 31) - 1), 0), "the tier A values");
    refused_then_killed("K2 tier A direction out 20 num 22", &s);
}
