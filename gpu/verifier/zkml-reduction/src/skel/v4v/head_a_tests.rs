//! Z2-B (D-27F, E-32) composed tests of head form A at C1b DEV byte 0xF5: the masked logit-row
//! batch (part 1) and row-scale batch (part 2) run through the real `verify_batch_claims_at`
//! head branch, the real `V4Verifier::head_final` / `bind_head`, the driver `end_test` and the real
//! C2' end verification. The prover side is a toy: honest masked batch units
//! (`masked_port::tests::toy_batch`), the mask and column cells written by hand into oracle 6
//! at the head frame, the linear claims opened by `prove_end` from those cells.
//!
//! Every refusal has an honest control (the first test), and each planted verifier-skip mutant
//! (`head_a::SkipGuard`) is shown to change a verdict.
//!
//! Scope: the statement byte 0xF5 and the head frame of a test door (`GEO`). The record frame of
//! 4096x16 and the GPU prover are not run here.

use super::head_a::{self, SkipGuard};
use super::tests::{cells, ci, f6_of, stmt, BOUND_T, MODEL_T, SEED};
use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::fasr_next::c2p_verify::prover::{self, Cheat, ClaimIn, CommitIn, LinTermIn, Order};
use crate::fasr_next::c2p_verify::verify::{kill as ckill, Rule, SETTLED};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::msc::MscLayout;
use crate::fasr_next::tags::MSC_ROOT6;
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as C;
use crate::resident::reduce::masked_port::{self as mp, tests as mpt};
use crate::resident::reduce::verify_batch_claims_at;
use crate::resident::reduce::BatchClaimsProof;
use crate::skel::mask_slot::{HeadGeo, HEAD_PORT_LAYER, HEAD_Q0, HEAD_SITE_NAMES, OEND_SCAL_CELLS};
use crate::skel::msc_prove::cell_in_block;
use crate::skel::v4drv::{self, EndDoor};
use crate::skel::v4port;
use crate::sumcheck_ext::SumcheckExtProof;
use ark_ff::{Field, One, Zero};
use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B};

const LABEL: &[u8] = b"v4v-head-a-t";
/// The head frame of the test doors: 4 weight rounds, then the head rounds; the scalar region
/// is the top `OEND_SCAL_CELLS` cells of the slot (below the pad slot of the test oracle).
const GEO: HeadGeo = HeadGeo { base: 3072, cells: 8192, round0: 4 };
/// Rounds of the logit unit and of the row-scale unit.
const KS: [usize; 2] = [3, 2];
/// Column cells of each head unit in oracle 6 (clear of the head frame and of the scalar region).
const F_OFF: [u64; 2] = [0, 64];

fn to_gf(x: C) -> gf::E {
    let mut b = [0u8; 24];
    x.write_le(&mut b);
    gf::E::from_bytes(&b).unwrap()
}

fn base_u64(x: C) -> u64 {
    let b = to_gf(x).to_bytes();
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

fn fcell(v: u64) -> gf::F {
    gf::F::from_canonical(v).expect("canonical")
}

fn slots() -> Vec<Slot> {
    vec![Slot { oracle: 5, name: "down_0".into(), offset: 0, log_size: 5 }]
}

fn end_chain_() -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-test", 1, FIELD_GF3, &[0; 32])
}

/// How the prover of a world departs from honest (for the verifier-skip mutants).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Forge {
    /// Honest.
    None,
    /// The end proof carries no sigma claim of the head units.
    NoSigma,
    /// Zero home masks and the consumer claims carry no scalar term (consistent with a verifier
    /// that adds no scalar term).
    NoScalar,
    /// Honest claim list, but the committed scalar cell of unit 0 is not the home mask that is
    /// inside the masked final (the B-1 failure class): a value forgery, same claim structure.
    ScalarCell,
    /// Honest claim list, but 1 committed round-block cell of unit 0 is not the mask that made
    /// its sigma: a value forgery of the sigma claim, same claim structure.
    MaskCell,
}

struct HW {
    st: V4Stmt,
    sec: Vec<u8>,
    singles: Vec<Claim>,
    /// A weight-side linear claim on oracle 5 (mode 7 has no clear weight claim), pushed first.
    extra: cv::LinClaim,
    units: Vec<mpt::ToyBatch>,
}

fn dev_stmt(ver: u8) -> V4Stmt {
    let mut st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    st.sv.stmt_version = ver;
    st
}

/// The linear claims the prover opens at `O_end`, written from the text of E-32: per unit the
/// consumer claim (column term, plus the scalar-group term unless forged away), then the sigma
/// claims (unless forged away).
fn prover_lin(units: &[mpt::ToyBatch], forge: Forge) -> Vec<Vec<LinTermIn>> {
    let mut consumers = Vec::new();
    let mut sigmas = Vec::new();
    let mut first = 0u64;
    for (u, ub) in units.iter().enumerate() {
        let k = ub.k;
        // the column of the unit split on its top variable: f(g) = (1 - g_top) f_lo(g') + g_top f_hi(g')
        let top = ub.g[k - 1];
        let low: Vec<gf::E> = ub.g[..k - 1].iter().map(|x| to_gf(*x)).collect();
        let mut terms = vec![
            LinTermIn { x: 1, slot: ClaimIn { offset: F_OFF[u], log_size: k as u32 - 1, point: low.clone() }, coef: to_gf(C::one() - top) },
            LinTermIn { x: 1, slot: ClaimIn { offset: F_OFF[u] + (1 << (k - 1)), log_size: k as u32 - 1, point: low }, coef: to_gf(top) },
        ];
        if forge != Forge::NoScalar {
            let one = C::one();
            let x = C::basis(1);
            let x2 = x * x;
            let kappa = ub.g[k - 1] * (one - ub.g[k - 1]);
            let q = HEAD_Q0 as u64 + u as u64;
            terms.push(LinTermIn {
                x: 1,
                slot: ClaimIn {
                    offset: GEO.base + GEO.cells - OEND_SCAL_CELLS + 4 * q,
                    log_size: 2,
                    point: vec![to_gf(x * (one + x).inverse().unwrap()), to_gf(x2 * (one + x2).inverse().unwrap())],
                },
                coef: to_gf(kappa * (one + x) * (one + x2)),
            });
        }
        consumers.push(terms);
        let mut kc = None;
        let mut st = Vec::new();
        for (j, g) in ub.g.iter().enumerate() {
            let d = if j == k - 1 { 3 } else { 2 };
            let at = GEO.base + 16 * (GEO.round0 + first + j as u64);
            for mut t in mp::round_block_with(&mut kc, *g, d, at).expect("block") {
                t.oracle = ORACLE_BOUNDARY;
                st.push(LinTermIn {
                    x: 1,
                    slot: ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.iter().map(|p| to_gf(*p)).collect() },
                    coef: to_gf(t.coef),
                });
            }
        }
        first += k as u64;
        sigmas.push(st);
    }
    let mut all = consumers;
    if forge != Forge::NoSigma {
        all.extend(sigmas);
    }
    all
}

/// The cells of the head frame, by hand: columns, mask blocks (t = 0 only), scalar groups. They
/// depend on the tables and the toy masks only, never on the transcript.
fn fill_head_cells(bcells: &mut [gf::F], units: &[mpt::ToyBatch]) {
    let total: u64 = KS.iter().map(|&k| k as u64).sum();
    let mut first = 0u64;
    for (u, ub) in units.iter().enumerate() {
        for (x, v) in ub.f.iter().enumerate() {
            bcells[F_OFF[u] as usize + x] = fcell(base_u64(*v));
        }
        for j in 0..ub.k {
            let d = if j == ub.k - 1 { 3 } else { 2 };
            let at = (GEO.base + 16 * (GEO.round0 + first + j as u64)) as usize;
            // the whole 16-cell frame: cells at position 2 of form D carry weight in `e1`
            for c in bcells[at..at + 16].iter_mut() {
                *c = fcell(0);
            }
            for e in 0..=d {
                for t in 0..3 {
                    let v = if t == 0 { mpt::toy_mask_coeff(j, e) } else { 0 };
                    bcells[at + cell_in_block(d, e, t).unwrap()] = fcell(v);
                }
            }
        }
        let q = HEAD_Q0 as u64 + u as u64;
        let at = (GEO.scal_cell(total, q, 0).unwrap()) as usize;
        assert_eq!(at as u64, GEO.base + GEO.cells - OEND_SCAL_CELLS + 4 * q, "scalar cell by hand");
        bcells[at] = fcell(base_u64(mpt::toy_m(0)));
        for t in 1..4 {
            bcells[at + t] = fcell(0);
        }
        first += ub.k as u64;
    }
}

fn world(forge: Forge) -> HW {
    let _scope = ckill::off_rule(Rule::Scope);
    v4port::force(Some(true));
    let mode = MODE_H1K3E;
    let st = dev_stmt(STMT_DEV_C1B);
    let mcells = cells(0xE5, MODEL_T.0, MODEL_T.1, mode, 5);
    let mut bcells = cells(0xE6, BOUND_T.0, BOUND_T.1, mode, 6);
    mpt::set_toy_m_zero(forge == Forge::NoScalar);
    // the tables first (a throwaway transcript), so that the cells and the roots are fixed
    let pre: Vec<mpt::ToyBatch> = KS.iter().enumerate().map(|(u, &k)| mpt::toy_batch(&mut Transcript::new(b"pre"), k, 9 + 100 * u as u64)).collect();
    fill_head_cells(&mut bcells, &pre);
    let total: u64 = KS.iter().map(|&k| k as u64).sum();
    if forge == Forge::ScalarCell {
        let at = GEO.scal_cell(total, HEAD_Q0 as u64, 0).unwrap() as usize;
        bcells[at] = fcell(base_u64(mpt::toy_m(0)) ^ 1);
    }
    if forge == Forge::MaskCell {
        let at = (GEO.base + 16 * GEO.round0) as usize + cell_in_block(2, 0, 0).unwrap();
        bcells[at] = fcell(mpt::toy_mask_coeff(0, 0) ^ 1);
    }
    let dry_ins = vec![
        CommitIn { log_n: MODEL_T.0, log_m: MODEL_T.1, layer: END_LAYER_FIELD, oracle: 5, mode, cells: mcells.clone() },
        CommitIn { log_n: BOUND_T.0, log_m: BOUND_T.1, layer: END_LAYER_FIELD, oracle: 6, mode, cells: bcells.clone() },
    ];
    let cl = vec![vec![], vec![ci(0, 11, 3), ci(2048, 10, 4)]];
    let dry = prover::prove_end(&mut end_chain_(), &SETTLED, &dry_ins, &cl, &[], &SEED, Order::Whir, Cheat::None);
    let head = f6_of(&st, vec![Vec::new()], dry.cs[0].root, dry.cs[1].root, Some(dry.cs[2].root), Vec::new());
    let vh = V4Verifier::new(st.clone(), &put_f6(&head), Doors::TestShapes).unwrap();
    let mut tp = Transcript::new(LABEL);
    tp.absorb_bytes(&st.sb14());
    tp.absorb_bytes(&vh.model_record().bytes());
    tp.absorb_bytes(&vh.boundary_record().bytes());
    TView::new(&mut tp).absorb(MSC_ROOT6, &dry.cs[1].root);
    let units: Vec<mpt::ToyBatch> = KS.iter().enumerate().map(|(u, &k)| mpt::toy_batch(&mut tp, k, 9 + 100 * u as u64)).collect();
    for (a, b) in pre.iter().zip(&units) {
        assert_eq!(a.f, b.f, "tables do not depend on the transcript");
    }
    mpt::set_toy_m_zero(false);
    let ins = vec![
        CommitIn { log_n: MODEL_T.0, log_m: MODEL_T.1, layer: END_LAYER_FIELD, oracle: 5, mode, cells: mcells },
        CommitIn { log_n: BOUND_T.0, log_m: BOUND_T.1, layer: END_LAYER_FIELD, oracle: 6, mode, cells: bcells },
    ];
    let ex = [ci(0, 13, 11), ci(8192, 13, 13)];
    let mut lin_in = vec![ex.iter().map(|e| LinTermIn { x: 0, slot: e.clone(), coef: gf::E::ONE }).collect::<Vec<_>>()];
    lin_in.extend(prover_lin(&units, forge));
    let end = prover::prove_end(&mut end_chain_(), &SETTLED, &ins, &cl, &lin_in, &SEED, Order::Whir, Cheat::None);
    assert_eq!(end.cs.iter().map(|c| c.root).collect::<Vec<_>>(), dry.cs.iter().map(|c| c.root).collect::<Vec<_>>(), "roots do not move");
    let sec = put_f6(&f6_of(&st, vec![Vec::new()], end.cs[0].root, end.cs[1].root, Some(end.cs[2].root), end.proof.clone()));
    v4port::force(None);
    let ev = end.lin.iter().find(|c| c.terms.len() == 2 && c.terms.iter().all(|t| t.oracle == ORACLE_MODEL)).expect("the extra claim").value;
    let extra = cv::LinClaim { terms: ex.iter().map(|e| cv::LinTerm { oracle: ORACLE_MODEL, offset: e.offset, log_size: 13, point: e.point.clone(), coef: gf::E::ONE }).collect(), value: ev };
    HW { st, sec, singles: end.claims[1].clone(), extra, units }
}

fn fail(what: &str) -> Refused {
    v4drv::refusal().unwrap_or_else(|| Refused { site: V4Site::Input, why: format!("{what}: no refusal kept") })
}

/// 1 run of the verifier body at the statement byte of `w`, no layer: the head units (as `f`
/// drives them), the boundary singles, `O_end` through the driver.
fn run_at(w: &HW, f: impl FnOnce(&HW, &mut Transcript) -> Option<()>) -> Result<[u8; 32], Refused> {
    let _scope = ckill::off_rule(Rule::Scope);
    mp::take_closings();
    mp::take_layer_closings(HEAD_PORT_LAYER);
    mp::take_c1b_refusal();
    head_a::set_test_geo(Some(GEO));
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes)?;
    v4port::force(Some(true));
    v4drv::install(v);
    msc_ds::begin_with(MscLayout::test_slot(GEO.base, GEO.cells), slots());
    let r = (|| {
        let mut t = Transcript::new(LABEL);
        v4drv::absorb_sb14_with(&mut t, Some(&w.st.sb14())).ok_or_else(|| fail("sb14"))?;
        v4drv::absorb_mr14(&mut t).ok_or_else(|| fail("mr14"))?;
        v4drv::absorb_br14(&mut t).ok_or_else(|| fail("br14"))?;
        // no layer proof in this world: its single layer is marked closed
        v4drv::with(|v| {
            let mut s = Sched::with_groups(1, 1);
            let ok = s.p2(0).and_then(|_| s.select(0)).and_then(|_| s.begin()).and_then(|_| s.finish());
            ok.map_err(|why| Refused { site: V4Site::Input, why })?;
            v.sched = s;
            Ok(())
        })
        .ok_or_else(|| fail("sched"))?;
        v4drv::with(|v| v.lin_claim(w.extra.clone())).ok_or_else(|| fail("extra"))?;
        f(w, &mut t).ok_or_else(|| fail("head"))?;
        for c in &w.singles {
            v4drv::with(|v| v.claim(ORACLE_BOUNDARY, c.clone())).ok_or_else(|| fail("single"))?;
        }
        let door = EndDoor { p: SETTLED, shapes: (MODEL_T, BOUND_T), chain: end_chain_(), want: None };
        v4drv::end_test(&mut t, door).ok_or_else(|| fail("end"))
    })();
    v4port::force(None);
    v4drv::take();
    head_a::set_test_geo(None);
    r
}

fn why_of(r: &Result<[u8; 32], Refused>) -> String {
    r.as_ref().err().map_or_else(|| "ACCEPT".into(), |e| e.why.clone())
}

/// The verifier arm of unit `u` through the real head branch; with `joined`, the joined opening's
/// consumer claim (column term at the unit's cells) through `head_final`, then into Lambda. `y`
/// overrides the value given to `head_final` (a lie about the masked final).
fn unit(w: &HW, u: usize, t: &mut Transcript, proof: &BatchClaimsProof, joined: bool, y: Option<C>) -> Option<()> {
    let ub = &w.units[u];
    let r = verify_batch_claims_at(HEAD_SITE_NAMES[u], ub.k, &ub.claims, t, proof)?;
    assert_eq!(r.point.len(), ub.k);
    if !joined {
        return Some(());
    }
    let y = y.unwrap_or(r.value);
    let top = r.point[ub.k - 1];
    let low: Vec<gf::E> = r.point[..ub.k - 1].iter().map(|x| to_gf(*x)).collect();
    let col = |offset: u64, coef: C| cv::LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size: ub.k as u32 - 1, point: low.clone(), coef: to_gf(coef) };
    let c = cv::LinClaim {
        terms: vec![col(F_OFF[u], C::one() - top), col(F_OFF[u] + (1 << (ub.k - 1)), top)],
        value: to_gf(r.value),
    };
    let c = v4drv::with(|v| v.head_final(HEAD_SITE_NAMES[u], c, to_gf(y)))?;
    v4drv::with(|v| v.lin_claim(c))
}

fn cp(p: &BatchClaimsProof) -> BatchClaimsProof {
    BatchClaimsProof { sumcheck: SumcheckExtProof { round_polys: vec![] }, f_final: p.f_final, masked: p.masked.clone() }
}

fn both(w: &HW, t: &mut Transcript) -> Option<()> {
    for u in 0..2 {
        unit(w, u, t, &w.units[u].proof, true, None)?;
    }
    Some(())
}

fn lin_len() -> usize {
    v4drv::with(|v| Ok(v.lambda.lin.len())).expect("driver installed")
}

#[test]
fn honest_masked_head_form_a_is_accepted_and_its_closings_are_the_provers() {
    let w = world(Forge::None);
    let r = run_at(&w, |w, t| {
        both(w, t)?;
        let cl = mp::layer_closings(HEAD_PORT_LAYER);
        assert_eq!(cl.len(), 2, "1 head closing per masked unit");
        for (u, c) in cl.iter().enumerate() {
            assert_eq!(c.call, HEAD_SITE_NAMES[u], "closing tagged with its site, in order");
            assert_eq!(c.sigma, w.units[u].sigma, "verifier sigma = the prover's true mask sum");
            assert_eq!(c.finals, vec![w.units[u].a], "masked final as sent");
            assert_eq!(c.point.len(), KS[u]);
        }
        assert_eq!(lin_len(), 3, "the weight-side claim and 2 consumer claims before O_end");
        Some(())
    });
    println!("Z2B head form A at 0xF5, 2 masked head units, O_end mode 7: {}", why_of(&r));
    r.expect("honest masked head accepted");
}

#[test]
fn binder_adds_one_sigma_claim_per_unit() {
    let w = world(Forge::None);
    let _ = run_at(&w, |w, t| {
        both(w, t)?;
        let cl = mp::take_layer_closings(HEAD_PORT_LAYER);
        assert_eq!(cl.len(), 2);
        let n = v4drv::with(|v| v.bind_head(cl))?;
        assert_eq!(n, 2, "2 sigma claims");
        assert_eq!(lin_len(), 5, "weight-side + 2 consumer + 2 sigma");
        Some(())
    });
}

#[test]
fn clear_logit_and_rowscale_batches_are_refused_by_part_name_at_0xf5() {
    let w = world(Forge::None);
    let mut seen = 0;
    for u in 0..2 {
        let _ = run_at(&w, |w, t| {
            let mut clear = cp(&w.units[u].proof);
            clear.masked = None;
            let r = verify_batch_claims_at(HEAD_SITE_NAMES[u], w.units[u].k, &w.units[u].claims, t, &clear);
            assert!(r.is_none(), "clear form refused");
            let name = mp::take_c1b_refusal();
            assert_eq!(name, Some(mp::NAME_C1B_PART[u]), "refused by the part's own name");
            println!("Z2B clear {} at 0xF5: REFUSED {}", HEAD_SITE_NAMES[u], name.unwrap());
            seen += 1;
            Some(())
        });
    }
    assert_eq!(seen, 2, "both parts tested");
}

#[test]
fn part_12_rowscale_out_stays_on_the_list_at_0xf5() {
    // Documented blocker (READY): the declared final_rf is a clear value feeding the tie factors.
    assert!(mp::CLEAR_AT_C1B.iter().any(|p| p.number() == 12), "part 12 is still a clear part");
    assert!(mp::c1b_gate_byte(STMT_DEV_C1B, mp::ClearPart::RowscaleOutHead).is_ok());
    assert_eq!(mp::CLEAR_AT_C1B.len(), 11, "13 less parts 1 and 2");
    assert!(!mp::CLEAR_AT_C1B.iter().any(|p| p.number() == 1 || p.number() == 2));
}

#[test]
fn tampered_unit_and_wrong_end_claim_are_refused() {
    let w = world(Forge::None);
    assert!(run_at(&w, both).is_ok(), "control: honest accepted");
    // a changed masked final, a changed round, a changed mu_t
    type Edit = fn(&mut BatchClaimsProof);
    let edits: [(&str, Edit); 3] = [
        ("final", |p| p.masked.as_mut().unwrap().finals[0] += C::one()),
        ("round", |p| p.masked.as_mut().unwrap().rounds[0][0] += C::one()),
        ("mu_t", |p| p.masked.as_mut().unwrap().mu_t += C::one()),
    ];
    for u in 0..2 {
        for (name, edit) in edits {
            let r = run_at(&w, |w, t| {
                let mut p = cp(&w.units[u].proof);
                edit(&mut p);
                for i in 0..2 {
                    if i == u {
                        unit(w, i, t, &p, true, None)?;
                    } else {
                        unit(w, i, t, &w.units[i].proof, true, None)?;
                    }
                }
                Some(())
            });
            println!("Z2B tamper unit {u} {name}: {}", why_of(&r));
            assert!(r.is_err(), "tampered {name} of unit {u} must be refused");
        }
    }
    // a joined value that is not the masked final
    let r = run_at(&w, |w, t| unit(w, 0, t, &w.units[0].proof, true, Some(w.units[0].a + C::one())));
    println!("Z2B joined value not the masked final: {}", why_of(&r));
    assert!(why_of(&r).contains(head_a::NAME_HEAD_FINAL));
    // a wrong claim at O_end: the consumer claim value moved after the binding
    let r = run_at(&w, |w, t| {
        both(w, t)?;
        v4drv::with(|v| {
            v.lambda.lin[1].value = v.lambda.lin[1].value + gf::E::ONE;
            Ok(())
        })
    });
    println!("Z2B wrong O_end consumer value: {}", why_of(&r));
    assert!(r.is_err(), "wrong O_end claim refused");
    // and a moved column cell claim: the first term's point
    let r = run_at(&w, |w, t| {
        both(w, t)?;
        v4drv::with(|v| {
            v.lambda.lin[1].terms[0].offset += 1;
            Ok(())
        })
    });
    println!("Z2B wrong O_end column offset: {}", why_of(&r));
    assert!(r.is_err());
}

#[test]
fn head_structure_refusals_are_by_name() {
    let w = world(Forge::None);
    // order: closings reversed
    let r = run_at(&w, |w, t| {
        both(w, t)?;
        let mut cl = mp::take_layer_closings(HEAD_PORT_LAYER);
        cl.reverse();
        v4drv::with(|v| v.bind_head(cl)).map(|_| ())
    });
    assert!(why_of(&r).contains(head_a::NAME_HEAD_ORDER), "{}", why_of(&r));
    // the logit unit dropped (private profile needs it)
    let r = run_at(&w, |w, t| {
        unit(w, 1, t, &w.units[1].proof, true, None)?;
        let cl = mp::take_layer_closings(HEAD_PORT_LAYER);
        v4drv::with(|v| v.bind_head(cl)).map(|_| ())
    });
    assert!(why_of(&r).contains(head_a::NAME_HEAD_MISSING), "{}", why_of(&r));
    // a joined opening with no closing
    let r = run_at(&w, |w, t| {
        let c = cv::LinClaim { terms: vec![], value: gf::E::ONE };
        let _ = &t;
        v4drv::with(|v| v.head_final(HEAD_SITE_NAMES[1], c, gf::E::ONE)).map(|_| ())
    });
    assert!(why_of(&r).contains(head_a::NAME_HEAD_NO_CLOSING), "{}", why_of(&r));
    // a closing with no joined opening
    let r = run_at(&w, |w, t| {
        unit(w, 0, t, &w.units[0].proof, true, None)?;
        unit(w, 1, t, &w.units[1].proof, false, None)?;
        let cl = mp::take_layer_closings(HEAD_PORT_LAYER);
        v4drv::with(|v| v.bind_head(cl)).map(|_| ())
    });
    assert!(why_of(&r).contains(head_a::NAME_HEAD_UNUSED), "{}", why_of(&r));
    // the same joined opening twice
    let r = run_at(&w, |w, t| {
        unit(w, 0, t, &w.units[0].proof, true, None)?;
        let c = cv::LinClaim { terms: vec![], value: gf::E::ONE };
        v4drv::with(|v| v.head_final(HEAD_SITE_NAMES[0], c, to_gf(w.units[0].a))).map(|_| ())
    });
    assert!(why_of(&r).contains(head_a::NAME_HEAD_ORDER), "{}", why_of(&r));
}

#[test]
fn frozen_0xf4_is_unchanged() {
    // the head sites stay clear at 0xF4: the gates are inert and the joined claim is not touched
    for site in HEAD_SITE_NAMES {
        assert!(!mp::head_masked_at(STMT_DEV, site), "{site} is not a head unit at 0xF4");
        assert!(mp::head_masked_at(STMT_DEV_C1B, site), "{site} is a head unit at 0xF5");
    }
    assert!(!mp::head_masked_at(0x04, "logit_row_batch"));
    // clear decode: the clear sites are decoded in clear at 0xF4, not at 0xF5
    mp::set_statement_byte(STMT_DEV);
    assert!(mp::clear_decode("logit_row_batch") && mp::clear_decode("rowscale_batch"));
    mp::set_statement_byte(STMT_DEV_C1B);
    assert!(!mp::clear_decode("logit_row_batch") && !mp::clear_decode("rowscale_batch"));
    // 0xF4: a masked block at the clear site is refused by name; head_final is the identity
    let w = world(Forge::None);
    mp::set_statement_byte(STMT_DEV);
    mp::take_closings();
    let mut t = Transcript::new(LABEL);
    let r = verify_batch_claims_at("logit_row_batch", w.units[0].k, &w.units[0].claims, &mut t, &w.units[0].proof);
    assert!(r.is_none(), "masked block at a clear site refused at 0xF4");
    assert!(mp::layer_closings(HEAD_PORT_LAYER).is_empty(), "no head closing at 0xF4");
    let mut st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    st.sv.stmt_version = STMT_DEV;
    let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let mut v = V4Verifier::new(st, &sec, Doors::TestShapes).unwrap();
    let c = cv::LinClaim { terms: vec![], value: gf::E::ONE };
    let out = v.head_final("logit_row_batch", c.clone(), gf::E::ONE).unwrap();
    assert_eq!(out, c, "0xF4 head_final is the identity");
    assert_eq!(v.bind_head(Vec::new()).unwrap(), 0, "0xF4 binder adds nothing");
    mp::set_statement_byte(0x04);
}

#[test]
fn planted_verifier_skip_mutants_change_a_verdict() {
    // sigma: a prover that never opens the head sigma claims is refused, unless the verifier skips them
    let w = world(Forge::NoSigma);
    let real = run_at(&w, both);
    println!("Z2B NoSigma prover, real verifier: {}", why_of(&real));
    assert!(real.is_err(), "no sigma claim in the end proof is refused");
    let mutant = {
        let _g = SkipGuard::on(true, false);
        run_at(&w, both)
    };
    println!("Z2B NoSigma prover, skip_sigma mutant: {}", why_of(&mutant));
    assert!(mutant.is_ok(), "mutant: skipping the sigma claims accepts a head with no mask binding");
    // scalar: zero home masks, no scalar term in the consumer claim
    let w = world(Forge::NoScalar);
    let real = run_at(&w, both);
    println!("Z2B NoScalar prover, real verifier: {}", why_of(&real));
    assert!(real.is_err(), "a consumer claim without the scalar term is refused");
    let mutant = {
        let _g = SkipGuard::on(false, true);
        run_at(&w, both)
    };
    println!("Z2B NoScalar prover, skip_scalar mutant: {}", why_of(&mutant));
    assert!(mutant.is_ok(), "mutant: skipping the scalar term accepts the unmasked consumer claim");
    // the honest world is refused under each mutant (the checks are load-bearing both ways)
    let w = world(Forge::None);
    assert!(run_at(&w, both).is_ok());
    {
        let _g = SkipGuard::on(true, false);
        assert!(run_at(&w, both).is_err(), "honest world refused when the sigma claims are skipped");
    }
    {
        let _g = SkipGuard::on(false, true);
        assert!(run_at(&w, both).is_err(), "honest world refused when the scalar term is skipped");
    }
}

// ---- Z2-B fix pass (Opus review of 0f2608934): B-2 door geometry, T-a, T-b value-level controls ----

/// The Lambda linear claims of a run, as shapes: per claim the (oracle, offset, log_size, point length)
/// of every term. A forged commitment moves the root and so every challenge and value; the shape of
/// the claim list is what a structure check can see.
fn lin_shapes() -> Vec<Vec<(u32, u64, u32, usize)>> {
    v4drv::with(|v| {
        Ok(v.lambda.lin.iter().map(|c| c.terms.iter().map(|t| (t.oracle, t.offset, t.log_size, t.point.len())).collect()).collect())
    })
    .expect("driver installed")
}

/// T-a (the B-1 class): the claim list has the honest shape (3 claims, same oracles, offsets, sizes),
/// but the committed scalar cell is not the home mask inside the masked final. The refusal must come
/// from a value check (end proof round 0), not from a structure or count name; the honest world is
/// accepted.
#[test]
fn committed_scalar_cell_off_the_mask_in_the_final_is_refused_on_value_not_on_claims() {
    let honest = world(Forge::None);
    let forged = world(Forge::ScalarCell);
    let seen = std::cell::RefCell::new(Vec::new());
    let ok = run_at(&honest, |w, t| {
        both(w, t)?;
        seen.borrow_mut().push(lin_shapes());
        Some(())
    });
    assert!(ok.is_ok(), "control: the honest world is accepted: {}", why_of(&ok));
    let r = run_at(&forged, |w, t| {
        both(w, t)?;
        seen.borrow_mut().push(lin_shapes());
        Some(())
    });
    let why = why_of(&r);
    println!("Z2B value forgery, scalar cell off the mask in the final: {why}");
    let seen = seen.into_inner();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].len(), 3, "weight-side claim and 2 consumer claims");
    assert_eq!(seen[0], seen[1], "same claim list shape as the honest world");
    assert!(r.is_err(), "a scalar cell that is not the mask in A(r) must be refused");
    for name in [head_a::NAME_HEAD_NO_CLOSING, head_a::NAME_HEAD_FINAL, head_a::NAME_HEAD_ORDER, head_a::NAME_HEAD_UNUSED, head_a::NAME_HEAD_MISSING, head_a::NAME_HEAD_SHAPE] {
        assert!(!why.contains(name), "refused on a value, not on structure ({name}): {why}");
    }
    assert!(!why.contains(NAME_COUNT_SCHED), "not a count refusal: {why}");
}

/// T-b: 1 committed round-block cell of unit 0 is not the mask behind its sigma. The prover's claim
/// list is the honest one (same cells claimed, same binder output: 2 sigma claims); the refusal
/// is on the sigma value at the end proof, not on a structure name. Honest control: accepted.
#[test]
fn committed_mask_cell_off_the_sigma_is_refused_on_value() {
    let forged = world(Forge::MaskCell);
    let honest = world(Forge::None);
    assert!(run_at(&honest, both).is_ok(), "control: honest accepted");
    let r = run_at(&forged, both);
    let why = why_of(&r);
    println!("Z2B value forgery, round-block cell off the sigma: {why}");
    assert!(r.is_err(), "a round-block cell that is not the mask behind sigma is refused");
    for name in [head_a::NAME_HEAD_NO_CLOSING, head_a::NAME_HEAD_FINAL, head_a::NAME_HEAD_ORDER, head_a::NAME_HEAD_UNUSED, head_a::NAME_HEAD_MISSING, head_a::NAME_HEAD_SHAPE, NAME_COUNT_SCHED] {
        assert!(!why.contains(name), "refused on a value, not on structure ({name}): {why}");
    }
}

/// The file route (door None, private profile): the driver's T-O3 count line `want.2 += n_head`
/// runs. `private_schedule(1, 0, 0)` is (0 model, 4 boundary, 7 linear); the world has the weight-side
/// claim and 2 consumer claims, `fill_lin` fillers, then 2 head sigma claims from the binder.
/// Returns the refusal text of the end (the toy end proof cannot be accepted by the record door).
fn file_route(w: &HW, fill_lin: usize) -> String {
    let _scope = ckill::off_rule(Rule::Scope);
    mp::take_closings();
    mp::take_layer_closings(HEAD_PORT_LAYER);
    mp::take_c1b_refusal();
    head_a::set_test_geo(Some(GEO));
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes).expect("verifier");
    v4port::force(Some(true));
    v4drv::install(v);
    v4drv::set_heads(0, 0);
    msc_ds::begin_with(MscLayout::test_slot(GEO.base, GEO.cells), slots());
    let mut t = Transcript::new(LABEL);
    let r = (|| {
        v4drv::absorb_sb14_with(&mut t, Some(&w.st.sb14())).ok_or_else(|| fail("sb14"))?;
        v4drv::absorb_mr14(&mut t).ok_or_else(|| fail("mr14"))?;
        v4drv::absorb_br14(&mut t).ok_or_else(|| fail("br14"))?;
        v4drv::with(|v| {
            let mut s = Sched::with_groups(1, 1);
            let ok = s.p2(0).and_then(|_| s.select(0)).and_then(|_| s.begin()).and_then(|_| s.finish());
            ok.map_err(|why| Refused { site: V4Site::Input, why })?;
            v.sched = s;
            Ok(())
        })
        .ok_or_else(|| fail("sched"))?;
        v4drv::with(|v| v.lin_claim(w.extra.clone())).ok_or_else(|| fail("extra"))?;
        both(w, &mut t).ok_or_else(|| fail("head"))?;
        for _ in 0..fill_lin {
            v4drv::with(|v| v.lin_claim(w.extra.clone())).ok_or_else(|| fail("filler"))?;
        }
        for c in w.singles.iter().chain(w.singles.iter()) {
            v4drv::with(|v| v.claim(ORACLE_BOUNDARY, c.clone())).ok_or_else(|| fail("single"))?;
        }
        Ok::<(), Refused>(())
    })();
    assert!(r.is_ok(), "the world builds: {:?}", r.err().map(|e| e.why));
    let end = v4drv::end(&mut t);
    let why = v4drv::refusal().map(|e| e.why).unwrap_or_else(|| if end.is_some() { "ACCEPT".into() } else { "no refusal kept".into() });
    v4port::force(None);
    v4drv::take();
    head_a::set_test_geo(None);
    why
}

/// T-b (count line): the T-O3 line `want.2 += n_head` of the file route is reached at 0xF5. With 4
/// fillers the Lambda has 7 linear claims before O_end and 9 after the binder (7 + n_head 2): the
/// count line passes (the end then refuses on its own, later). 1 filler more or fewer is refused
/// by NAME_COUNT_SCHED. A verifier that drops `+= n_head` refuses the exact world (mutant run).
#[test]
fn file_route_count_line_adds_the_head_sigma_claims_and_is_exact() {
    let w = world(Forge::None);
    let exact = file_route(&w, 4);
    println!("Z2B file route count line, exact world: {exact}");
    assert!(!exact.contains(NAME_COUNT_SCHED), "the exact count passes the count line: {exact}");
    let more = file_route(&w, 5);
    println!("Z2B file route count line, 1 claim more: {more}");
    assert!(more.starts_with(NAME_COUNT_SCHED), "{more}");
    let fewer = file_route(&w, 3);
    println!("Z2B file route count line, 1 claim fewer: {fewer}");
    assert!(fewer.starts_with(NAME_COUNT_SCHED), "{fewer}");
    // the count line names n_head: schedule (0, 4, 7) + 2 head sigma claims
    assert!(more.contains("(0, 4, 10)") && more.contains("schedule (0, 4, 9)"), "{more}");
}

/// B-2: a test-support (TestShapes) verifier with no toy frame reads the statement layout, so a real
/// head proof is not refused for want of a test frame; the toy frame still wins when set; a shape
/// with no registered layout is refused by name; the Record door never reads the toy frame.
#[test]
fn head_geo_reads_the_statement_layout_when_no_test_frame_is_set() {
    head_a::set_test_geo(None);
    let st = dev_stmt(STMT_DEV_C1B);
    let sec = put_f6(&f6_of(&st, vec![Vec::new()], [9; 32], [8; 32], Some([6; 32]), Vec::new()));
    let mut v = V4Verifier::new(st, &sec, Doors::TestShapes).unwrap();
    let lay = MscLayout::pe(128, 1).expect("the 1x128x1 layout has an MSC slot");
    let want = HeadGeo { base: lay.base(), cells: lay.cells(), round0: crate::skel::msc_prove::schedule_ks(1).iter().map(|&k| k as u64).sum() };
    assert_eq!(v.head_geo().expect("no test frame: the layout frame"), want, "layout frame, not a refusal");
    // the toy frame wins on a test door when it is set
    head_a::set_test_geo(Some(GEO));
    assert_eq!(v.head_geo().unwrap(), GEO);
    // the Record door ignores the toy frame
    v.doors = Doors::Record;
    assert_eq!(v.head_geo().unwrap(), want, "Record door reads the layout, never the toy frame");
    head_a::set_test_geo(None);
    // a shape with no registered layout is refused by name, on every door
    v.st.shape = (1, 100, 1);
    let e = v.head_geo().unwrap_err();
    assert!(e.why.starts_with(NAME_MSC_LAYOUT), "{}", e.why);
    v.doors = Doors::TestShapes;
    let e = v.head_geo().unwrap_err();
    assert!(e.why.starts_with(NAME_MSC_LAYOUT), "{}", e.why);
}
