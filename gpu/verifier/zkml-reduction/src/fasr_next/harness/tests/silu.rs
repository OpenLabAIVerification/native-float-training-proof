//! The version-4 SiLU swap on the composed 1-layer verifier (spec v1.4.5
//! 11.2 (g), SI1 to SI15 as far as the slice reaches). The gate cast is the
//! 2nd instance next to the form B1 `mlp.h`; its incoming claim is
//! `(r_h, v_s)`. The public SiLU table (rank order) comes from D1's
//! reference (`cast_exact_ref::v14::silu_rank`); the rank map and the X7
//! gate term are the verifier author's, written from 11.2 (b), (c).
//! Not here: SI10 (`normed_op_frac + 1`, the port ledger EQUALITY row, not
//! in `LayerV`) and the Hadamard side. k = 2 is not run: statement version 4
//! fixes GF(p^3) (spec 11.1 S-V at 4). B1 needs `RT = 24`: run on a box,
//! release build.

use super::b1v4::{Forged, go, go_prove, go_prove_c, honest, ocp_nonsat_q, verdict, with_plain};
use super::*;
use crate::cast_exact_ref::{CastSpec, v14};
use crate::fasr_next::cast_exact::SiluTab;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::{set_late_x1, set_silu_keep_2f, set_silu_rank_order};

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_silu_keep_2f(false);
        set_silu_rank_order(false);
        set_silu_shift(0);
        set_silu_stale(false);
        set_silu_move(None);
        set_producer_w(None);
        set_late_x1(false);
    }
}

pub(super) fn tab() -> SiluTab {
    SiluTab::new(v14::silu_rank(CastSpec::OCP448).iter().map(|&u| B::from(u)).collect())
}

fn gate(f: u32) -> CastInst {
    inst_n(cast_kind::GATE, 1, ocp_nonsat_q(f), WMODE_VIRTUAL, NV).with_silu(tab())
}

fn layer(f: u32, ws: &[i128], forge: &[(usize, usize)]) -> Forged {
    let base = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let g = gate(f);
    let w = wit(&g, ws, forge);
    with_plain(&base, &g, w)
}

const NV: u32 = 5;

#[test]
fn silu_honest_gate_accepts_at_the_edges() {
    let _r = Reset;
    let t = |f: u32| 448i128 << f;
    let mut fails = 0;
    for (name, f, ws) in [
        ("f = 10", 10u32, { let mut v = vec![0i128; 32]; v[..5].copy_from_slice(&[5, -9, t(10), -t(10), 1 << 6]); v }),
        ("f = 53", 53, vec![5, -9, t(53), -t(53)]),
        ("all saturated", 20, vec![t(20); 32]),
        ("only -0 and +0 codes", 20, (0..32).map(|i| if i % 2 == 0 { 0 } else { -1 }).collect()),
    ] {
        let l = layer(f, &ws, &[]);
        let r = go::<Gl3>(&l, None);
        println!("HONEST silu gate {name} (k = 3): {}", verdict(&r));
        fails += (r != Ok(())) as usize;
    }
    assert_eq!(fails, 0);
}

/// A forgery at `site`, then its kill (site off): the layer accepts.
fn frow(name: &str, site: Site, l: &Forged) -> bool {
    let mut gp = go_prove::<Gl3>(l);
    let r = gp.go(None);
    let hit = r == Err(Some(site));
    println!("FORGERY silu {name} (k = 3): {} (expected: {site:?}){}", verdict(&r), if hit { "" } else { " WRONG SITE" });
    let k = {
        let _off = mutate(site);
        gp.go(None)
    };
    println!("KILL silu {name} (k = 3), {site:?} off: {}{}", verdict(&k), if k == Ok(()) { "" } else { " UNEXPECTED" });
    hit && k == Ok(())
}

#[test]
fn silu_si1_si4_si5_forgeries_name_their_site_and_each_has_a_kill() {
    let _r = Reset;
    let mut ok = true;
    // SI1: v_s + 1 with the codes kept: the X7 DS meets the true table.
    set_silu_shift(1);
    ok &= frow("SI1 silu + 1, code kept", Site::ScRoundSum, &layer(20, &[5, -9, 77], &[]));
    set_silu_shift(0);
    // SI4: a cell with w = 0 moved to another code with the same SILU value:
    // the SiLU term alone accepts, the cast range refuses.
    {
        let g = gate(20);
        let sc = g.silu.as_ref().unwrap().code_order_honest();
        let c0 = code(&g.table, 0).unwrap();
        let c1 = (0..=0xFEusize).find(|&c| c != 0x7F && c != c0 && sc[c] == sc[c0]).expect("another live code with the same value");
        ok &= frow("SI4 code moved to a code with the same SILU", Site::RangeIdentity, &layer(20, &[0, 5], &[(0, c1)]));
    }
    // SI5: the NaN code 0x7F at a saturated cell.
    ok &= frow("SI5 NaN code 0x7F at a saturated cell", Site::RangeIdentity, &layer(20, &[448 << 20, 5], &[(0, 0x7F)]));
    assert!(ok);
}

#[test]
fn silu_si8_and_si14_mutants_fail_an_honest_proof() {
    let _r = Reset;
    let l = layer(20, &[5, -9, 77, 1 << 25], &[]);
    assert_eq!(go::<Gl3>(&l, None), Ok(()), "honest twin");
    set_silu_rank_order(true);
    let r8 = go::<Gl3>(&l, None);
    set_silu_rank_order(false);
    println!("MUTANT silu SI8 digest order read at the code index, honest proof (k = 3): {}", verdict(&r8));
    assert!(r8.is_err(), "SI8");
    set_silu_keep_2f(true);
    let r14 = go::<Gl3>(&l, None);
    set_silu_keep_2f(false);
    println!("MUTANT silu SI14 2^f and col_val kept, honest proof (k = 3): {}", verdict(&r14));
    assert!(r14.is_err(), "SI14");
}

#[test]
fn silu_arm_digest_and_grid_screens_refuse_before_any_challenge() {
    let _r = Reset;
    let l = layer(20, &[5, -9, 77], &[]);
    // The edits are the verifier's: 1 proof of the honest layer.
    let mut gp = go_prove::<Gl3>(&l);
    assert_eq!(gp.go(None), Ok(()), "honest twin");
    type T = Box<dyn Fn(&mut LayerProof<Gl3>, &mut Vec<CastClaim<Gl3>>, &mut LayerStmt)>;
    let rows: Vec<(&str, Site, T)> = vec![
        ("SI11 port SiLU arm at version 4 (no table at the gate)", Site::StmtVerForm, Box::new(|_, _, s| s.casts[1].silu = None)),
        ("SI11 r_h gate at version 3", Site::StmtVerForm, Box::new(|_, _, s| s.version = 3)),
        ("SI9 SILU digest changed", Site::Statement, Box::new(|_, _, s| s.casts[1].silu.as_mut().unwrap().digest[0] ^= 1)),
        ("SI9 SILU entry changed", Site::Statement, Box::new(|_, _, s| s.casts[1].silu.as_mut().unwrap().rank[3] += B::from(1u64))),
    ];
    for (name, site, t) in rows {
        let r = gp.go(Some(&*t));
        println!("FORGERY silu {name} (k = 3): {} (expected: {site:?})", verdict(&r));
        assert_eq!(r, Err(Some(site)), "{name}");
        let k = {
            let _off = mutate(site);
            gp.go(Some(&*t))
        };
        println!("KILL silu {name} (k = 3), {site:?} off: {}{}", verdict(&k), if k == Ok(()) { "" } else { " (2nd defence)" });
    }
}

fn goc(l: &Forged, cheat: Cheat) -> Result<(), Option<Site>> {
    set_b1_sim(Some(l.sim.clone()));
    run_full::<Gl3>(&l.st, &l.w, &[], cheat, None).0
}

/// `frow` for a prover with a [`Cheat`].
fn frowc(name: &str, site: Site, l: &Forged, cheat: impl Fn() -> Cheat) -> bool {
    let mut gp = go_prove_c::<Gl3>(l, cheat());
    let r = gp.go(None);
    let hit = r == Err(Some(site));
    println!("FORGERY silu {name} (k = 3): {} (expected: {site:?}){}", verdict(&r), if hit { "" } else { " WRONG SITE" });
    let k = {
        let _off = mutate(site);
        gp.go(None)
    };
    println!("KILL silu {name} (k = 3), {site:?} off: {}{}", verdict(&k), if k == Ok(()) { "" } else { " UNEXPECTED" });
    hit && k == Ok(())
}

#[test]
fn silu_si2_si3_si7_forgeries_name_their_site_and_each_has_a_kill() {
    let _r = Reset;
    let mut ok = true;
    let ws = [5i128, -9, 77, 1 << 25];
    let l = layer(20, &ws, &[]);
    // Honest twin of the fitted prover: the fit claim is the verifier's.
    let hf = goc(&l, Cheat { ip_fit: true, ..Cheat::default() });
    println!("HONEST silu ip_fit prover, no lie (k = 3): {}", verdict(&hf));
    ok &= hf == Ok(());
    // SI2: SI1 with the X7 rounds fitted; the finals stay true.
    set_silu_shift(1);
    ok &= frowc("SI2 silu + 1, X7 rounds fitted", Site::IpFinal, &l, || Cheat { ip_fit: true, ..Cheat::default() });
    set_silu_shift(0);
    // SI3: Y2 moves 1 between 2 codes; the claim meets the moved Y2.
    let sc = gate(20).silu.as_ref().unwrap().code_order_honest();
    let (a, b) = (0x38usize, 0x40usize);
    assert_ne!(sc[a], sc[b]);
    set_silu_shift(canon(sc[a] - sc[b]));
    set_silu_move(Some((a, b)));
    ok &= frowc("SI3 Y2 moved to meet v_s'", Site::LsIdentity, &l, Cheat::default);
    set_silu_shift(0);
    set_silu_move(None);
    assert!(ok);
}

/// SI7: Y2 and the c numerator at a stale point, the claim met at it. At
/// version 4 the numerator is the verifier's own (11.9b (a) 4), so CodeLeafP
/// has nothing to compare: the stacked un-stack check is the only defence
/// (FtUnstack off: the layer accepts).
#[test]
fn silu_si7_stale_point_is_refused_by_the_stacked_batch() {
    let _r = Reset;
    let l = layer(20, &[5, -9, 77, 1 << 25], &[]);
    set_silu_stale(true);
    let mut gp = go_prove_c::<Gl3>(&l, Cheat::default());
    let r = gp.go(None);
    println!("FORGERY silu SI7 Y2 and the c numerator at a stale point (k = 3): {} (expected: FtUnstack; the spec names CodeLeafP, a version-3 path)", verdict(&r));
    let k = {
        let _off = mutate(Site::FtUnstack);
        gp.go(None)
    };
    println!("KILL silu SI7 (k = 3), FtUnstack off: {}", verdict(&k));
    set_silu_stale(false);
    assert_eq!(r, Err(Some(Site::FtUnstack)));
    assert_eq!(k, Ok(()));
}

/// SI12: LS-1 against the gate (ls/batch before the Y roots, the claim
/// raised and met through Y). The verifier refuses; the X1-root-after-beta
/// mutant verifier (with its order guard off) accepts the lie, and accepts
/// the same order with no lie.
#[test]
fn silu_si12_ls1_forger_needs_beta_after_the_y_roots() {
    let _r = Reset;
    let l = layer(20, &[5, -9, 77], &[]);
    let ls1 = |d: u64| Cheat { ls1: Some((1, d)), ..Cheat::default() };
    let mutant = |d: u64| {
        set_late_x1(true);
        let _off = mutate(Site::TranscriptOrder);
        let r = goc(&l, ls1(d));
        set_late_x1(false);
        r
    };
    let r = goc(&l, ls1(5));
    println!("FORGERY silu SI12 ls/batch before the Y roots, claim + 5 (k = 3): {} (expected: FtLayerRelation; the spec names LsIdentity)", verdict(&r));
    let k = mutant(5);
    println!("KILL silu SI12 ls/batch before the Y roots, claim + 5 (k = 3), X1-root-after-beta mutant with TranscriptOrder off: {}", verdict(&k));
    let z = mutant(0);
    println!("HONEST silu SI12 twin, ls/batch first, no lie, same mutant verifier (k = 3): {}", verdict(&z));
    let g = goc(&l, Cheat::default());
    println!("HONEST silu SI12 twin, spec order (k = 3): {}", verdict(&g));
    assert_eq!(r, Err(Some(Site::FtLayerRelation)));
    assert_eq!((k, z, g), (Ok(()), Ok(()), Ok(())));
}

/// SI13: the gate value claim at rho_D is not the matmul's: the producer
/// refuses; with the producer equal to the witness the layer accepts.
#[test]
fn silu_si13_gate_claim_off_the_matmul_is_refused_at_the_producer() {
    let _r = Reset;
    let l = layer(20, &[5, -9, 77], &[]);
    set_producer_w(Some((1, 0, 1)));
    let r = go::<Gl3>(&l, None);
    set_producer_w(None);
    println!("FORGERY silu SI13 producer binder, gate w differs from the gate matmul's (k = 3): {} (expected: REJECTED at the producer matmul of cast 1)", verdict(&r));
    let k = go::<Gl3>(&l, None);
    println!("KILL silu SI13 producer binder, gate w differs from the gate matmul's (k = 3), producer binder off (producer = the witness): {}", verdict(&k));
    assert_eq!(r, Err(None));
    assert_eq!(k, Ok(()));
}

/// SI15: a PIERRE480 gate with a SiLU table at a version-4 statement.
#[test]
fn silu_si15_pierre480_gate_is_refused_by_the_registry_screen() {
    let _r = Reset;
    let q = CastQuantizer { ty: TYPE_FP8, grid: GRID_PIERRE480, tie: TIE_AWAY, zero: ZERO_Z1, f: 20, saturable: 0 };
    let base = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let g = inst_n(cast_kind::GATE, 1, q, WMODE_VIRTUAL, NV).with_silu(tab());
    let w = wit(&g, &[5, -9, 77], &[]);
    let l = with_plain(&base, &g, w);
    let mut gp = go_prove::<Gl3>(&l);
    let r = gp.go(None);
    println!("FORGERY silu SI15 PIERRE480 gate with a SiLU table at version 4 (k = 3): {} (expected: StmtVerForm)", verdict(&r));
    let k = {
        let _off = mutate(Site::StmtVerForm);
        gp.go(None)
    };
    println!("KILL silu SI15 (k = 3), StmtVerForm off: {} (2nd defence)", verdict(&k));
    assert_eq!(r, Err(Some(Site::StmtVerForm)));
}
