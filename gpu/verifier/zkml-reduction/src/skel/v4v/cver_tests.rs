//! CVER tests on the composed caller `bind_port_closings`: each masked round
//! block must be the block of the verifier's own degree (M-X146 5(c)).

use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::msc::{TieItem, TieKind};
use crate::goldilocks::Ext as PE;
use crate::resident::reduce::masked_arm::block;
use crate::resident::reduce::masked_port as mp;
use crate::resident::reduce::masked_port::tests::{fresh_t, honest_hadamard};
use crate::skel::mask_slot::{round_frame_cell, slot_base};
use ark_ff::{Field, One};

const LN: u32 = 22;
const LAYER: u32 = 3;

fn e3(v: PE) -> gf::E {
    gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[v])).expect("GF(p^3) bytes")
}

fn lt(t: &crate::fasr_next::msc::LinTerm<PE>) -> cv::verify::LinTerm {
    let point: Vec<gf::E> = t.point.iter().map(|x| e3(*x)).collect();
    cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: e3(t.coef) }
}

/// 1 honest hadamard unit registered under `LAYER`; returns its closings.
fn arm() -> Vec<mp::Closing> {
    mp::set_statement(true);
    mp::take_closings();
    mp::B_PER_LAYER_TEST.with(|c| c.set(Some(0)));
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = Some((vec!["hadamard"], vec![])));
    crate::skel::v4port::set_layer(LAYER as usize);
    let (n, claim, proof, _) = honest_hadamard();
    mp::hadamard(n, &claim, &mut fresh_t(), &proof).expect("honest unit");
    mp::layer_closings(LAYER)
}

fn disarm() {
    mp::take_closings();
    mp::set_statement(false);
    let _ = mp::take_layer_closings(LAYER);
    let _ = crate::skel::v4port::end();
}

/// Commitments, groups and claims of the honest layer: sigma claims, then 1
/// Z-L7 scalar claim per final.
fn honest_layer() -> (Vec<Commitment>, Vec<TieItem>, Vec<LinClaim>, Vec<mp::Closing>) {
    let cl = arm();
    let cc = mp::closing_claims(LN, &cl).expect("closing claims");
    let mut d: Vec<LinClaim> = cc.lin.iter().map(|(_, c)| LinClaim { terms: c.terms.iter().map(lt).collect(), value: e3(c.value) }).collect();
    let (one, x) = (PE::one(), PE::basis(1));
    let x2 = x * x;
    let z = [x * (one + x).inverse().unwrap(), x2 * (one + x2).inverse().unwrap()];
    let tail = (one + x) * (one + x2);
    for f in &cc.finals {
        let t0 = cv::verify::LinTerm { oracle: 1, offset: 7, log_size: 4, point: vec![e3(z[0]); 4], coef: e3(one) };
        let t1 = cv::verify::LinTerm { oracle: 1, offset: f.cell, log_size: 2, point: vec![e3(z[0]), e3(z[1])], coef: e3(f.kappa * tail) };
        d.push(LinClaim { terms: vec![t0, t1], value: e3(f.value) });
    }
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for c in &cl {
        for j in 0..c.point.len() as u64 {
            items.push(TieItem { kind: TieKind::Block, cell: round_frame_cell(LN, r_i, j) - slot_base(LN) });
        }
        r_i += c.point.len() as u64;
    }
    let cs = vec![Commitment { root: [1; 32], log_n: LN, log_m: 0, layer: LAYER, oracle: mp::ORACLE_LAYER_MAIN, mode: MODE_H1K3E }];
    disarm();
    (cs, items, d, cl)
}

/// `bind_port_closings` on the honest layer after `edit` of its claims.
fn bind(edit: impl FnOnce(&mut Vec<LinClaim>)) -> Result<(), String> {
    let (cs, items, mut d, _) = honest_layer();
    edit(&mut d);
    assert!(!arm().is_empty(), "closings reach bind_port_closings");
    let r = bind_port_closings(LAYER, &cs, &d, &items).map_err(|e| e.why);
    disarm();
    r
}

/// The main-oracle terms at cell `at` replaced by `new` (point, coef).
fn swap(d: &mut [LinClaim], at: u64, new: &[(Vec<PE>, PE)]) {
    let t = &mut d[0].terms;
    let n0 = t.len();
    t.retain(|x| !(x.oracle == mp::ORACLE_LAYER_MAIN && x.offset == at));
    assert!(t.len() < n0, "no terms at cell {at}");
    for (p, k) in new {
        let point: Vec<gf::E> = p.iter().map(|x| e3(*x)).collect();
        t.push(cv::verify::LinTerm { oracle: mp::ORACLE_LAYER_MAIN, offset: at, log_size: point.len() as u32, point, coef: e3(*k) });
    }
}

/// M-X146 5(c): at a raised round a form D block, or the block of the other
/// raised degree, is refused by NAME_CLOSING_DROPPED (bind_layer_lin compare);
/// honest control first.
#[test]
fn mscdeg_round_block_of_the_wrong_degree_is_refused_by_name() {
    let (_, _, d, cl) = honest_layer();
    assert_eq!(cl.len(), 1);
    let c = &cl[0];
    let rounds: Vec<(PE, usize, u64)> = (0..c.point.len()).map(|j| (c.point[j], c.degs[j], round_frame_cell(LN, 0, j as u64))).collect();
    assert!(rounds.iter().any(|r| r.1 == 3) && rounds.iter().any(|r| r.1 == 4), "degrees {rounds:?}");
    let raised = rounds.iter().filter(|r| r.1 >= 3).count();
    assert_eq!(bind(|_| {}), Ok(()), "honest layer bound");
    let _ = d;
    let mut killed = 0usize;
    for &(g, dj, at) in rounds.iter().filter(|r| r.1 >= 3) {
        let fd: Vec<(Vec<PE>, PE)> = crate::fasr_next::msc::block_terms(g, at).unwrap().into_iter().map(|t| (t.point, t.coef)).collect();
        let e = bind(|d| swap(d, at, &fd)).expect_err("form D at a raised round");
        assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "form D at d {dj}: {e}");
        let other = if dj == 3 { 4 } else { 3 };
        let (ne, _) = block::block_shape(other).unwrap();
        let e = bind(|d| swap(d, at, &block::block_terms(g, ne))).expect_err("block of another degree");
        assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "degree {other} block at d {dj}: {e}");
        killed += 2;
    }
    assert!(raised > 0);
    assert_eq!(killed, 2 * raised);
}

/// P-CLAIM-352: the masked decode key is set at the verify entry, before any
/// read. A nonexistent path is refused at the first read, so the key must
/// already be set when `open_v4` returns Err.
#[test]
fn open_v4_sets_the_decode_key_from_the_adopted_byte_before_any_read() {
    use zkml_verifier::fasr_next::STMT_DEV;
    let sv = |b: u8| StatementVersion { stmt_version: b, field_id: FIELD_GL3, sb13: None, n_g: None };
    let nf = "/nonexistent/cver_entry_key.proof";
    mp::set_statement_byte(4);
    assert!(!mp::statement());
    assert!(open_v4(nf, &sv(STMT_DEV), None, None, Doors::Record).is_err());
    assert!(mp::statement() && mp::statement_byte() == STMT_DEV, "0xF4 sets the key on");
    assert!(open_v4(nf, &sv(4), None, None, Doors::Record).is_err());
    assert!(!mp::statement() && mp::statement_byte() == 4, "byte 4 sets the key off");
}

/// Record build: open_v4 refuses 0xF4 by name (site Statement) before any
/// read; the control (byte 4, same absent file) fails later, at the read.
#[test]
fn open_v4_refuses_0xf4_by_name_before_the_read_in_a_record_build() {
    use zkml_verifier::fasr_next::{DEV_BUILD, NAME_DEV_NOT_OF_RECORD, STMT_DEV};
    let sv = |b: u8| StatementVersion { stmt_version: b, field_id: FIELD_GL3, sb13: None, n_g: None };
    let nf = "/nonexistent/cver_door_entry.proof";
    let ctl = open_v4(nf, &sv(4), None, None, Doors::Record).map(|_| ()).expect_err("absent file");
    assert!(matches!(ctl.site, V4Site::Shape) && ctl.why.starts_with("undecodable"), "{}", ctl.line());
    let e = open_v4(nf, &sv(STMT_DEV), None, None, Doors::Record).map(|_| ()).expect_err("absent file");
    if DEV_BUILD {
        assert!(matches!(e.site, V4Site::Shape), "{}", e.line());
    } else {
        assert!(matches!(e.site, V4Site::Statement) && e.why == NAME_DEV_NOT_OF_RECORD, "{}", e.line());
    }
}

/// Record build: open_v4 refuses 0xF5 by its own name (site Statement) before any read, not by the
/// 0xF4 name; the control (byte 4, same absent file) fails later, at the read (Z2-A1 T-1).
#[test]
fn open_v4_refuses_0xf5_by_name_before_the_read_in_a_record_build() {
    use zkml_verifier::fasr_next::{DEV_BUILD, NAME_DEV_C1B_NOT_OF_RECORD, NAME_DEV_NOT_OF_RECORD, STMT_DEV_C1B};
    let sv = |b: u8| StatementVersion { stmt_version: b, field_id: FIELD_GL3, sb13: None, n_g: None };
    let nf = "/nonexistent/cver_door_entry_c1b.proof";
    let ctl = open_v4(nf, &sv(4), None, None, Doors::Record).map(|_| ()).expect_err("absent file");
    assert!(matches!(ctl.site, V4Site::Shape) && ctl.why.starts_with("undecodable"), "{}", ctl.line());
    let e = open_v4(nf, &sv(STMT_DEV_C1B), None, None, Doors::Record).map(|_| ()).expect_err("absent file");
    if DEV_BUILD {
        assert!(matches!(e.site, V4Site::Shape), "{}", e.line());
    } else {
        assert!(matches!(e.site, V4Site::Statement) && e.why == NAME_DEV_C1B_NOT_OF_RECORD, "{}", e.line());
        assert_ne!(e.why, NAME_DEV_NOT_OF_RECORD, "0xF5 is not refused by the 0xF4 name");
    }
}

/// A masked unit decodes at the 0xF4 key and is refused at the wrong key.
#[test]
fn masked_unit_decodes_at_the_right_key_and_is_refused_at_the_wrong_key() {
    use crate::proof_wire::ProofWire;
    use crate::stark::attn::ext::GenRopeProofExt;
    use crate::sumcheck_ext::SumcheckExtProof;
    use zkml_verifier::wire::Reader;
    let one = PE::one();
    let unit = GenRopeProofExt {
        sumcheck: SumcheckExtProof { round_polys: vec![[one, one, one]; 2] },
        x_final: one,
        masked: Some(mp::MaskedPort { mu_t: one, rounds: vec![vec![one; 3]; 2], finals: vec![one] }),
    };
    let mut w = Vec::new();
    mp::set_statement_byte(0xF4);
    unit.put(&mut w);
    let decode = |byte: u8| {
        mp::set_statement_byte(byte);
        let mut r = Reader::new(&w);
        let a = GenRopeProofExt::get(&mut r)?;
        r.finish()?;
        Ok::<_, zkml_verifier::wire::WireError>(a)
    };
    let a = decode(0xF4).expect("0xF4 proof decodes with no bytes left");
    assert!(a.masked.is_some(), "masked tail read at the 0xF4 key");
    assert!(decode(4).is_err(), "wrong key: the masked tail is left unread and refused");
    mp::set_statement_byte(4);
}
