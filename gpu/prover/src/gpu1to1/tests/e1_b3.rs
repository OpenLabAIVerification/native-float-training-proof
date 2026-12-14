#![cfg(test)]
//! E1 b3: the AK3 layer prover at statement version 4 fills
//! `LayerProof.stacks` from the stacked FT engine (`dev_ft_e1_stacked`).
//! The device proof must equal the host harness prover (D2, `prove_stacked`)
//! byte for byte with equal chain digests, and D2's `LayerV` must accept it.
//! The AK3 prover has no B1 unit yet, so the layers have no `mlp.h` and the
//! verifier runs with the site `StmtVerForm` off (its only check that needs
//! the B1 cast); every other check of `LayerV` stays on.

use super::ak3::*;
use crate::gpu1to1::ak3::Eng;
use crate::gpu1to1::ak3_layer::prove_layer_dev;
use ark_ff::One;
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::field::gl3::Gl3;
use zkml_reduction::fasr_next::field::{B, ChallengeField, embed_i128};
use zkml_reduction::fasr_next::fs::{FsChain, RecordingChain};
use zkml_reduction::fasr_next::harness::{
    CastWitness, Cheat, ExpWitness, Phase1, ReqWitness, absorb_p2, honest_sigma_m, phase1_x, prove_layer_x, req_witness,
};
use zkml_reduction::fasr_next::exp::ExpLayer;
use zkml_reduction::fasr_next::requant::ReqInst;
use zkml_reduction::fasr_next::site::{Site, clear_reject, last_reject, mutate};
use zkml_verifier::fasr_next::*;

type C3 = Gl3;
type Case = (&'static str, LayerStmt, Vec<CastWitness>, Vec<ReqWitness>, Option<ExpWitness>);

fn ocp(f: u32) -> CastQuantizer {
    CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f, saturable: 0 }
}
fn bf(f: u32) -> CastQuantizer {
    CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f, saturable: 0 }
}
fn inst(kind: u8, no: u16, q: CastQuantizer, n: u32) -> CastInst {
    let w_mode = if kind == cast_kind::N1_WIDE { WMODE_COMMITTED } else { WMODE_VIRTUAL };
    CastInst::new(CastParams { kind, instance: no, q, wide_frac: q.f + 2, w_mode, n_vars: n }).expect("statement")
}
fn v4(mut st: LayerStmt) -> LayerStmt {
    st.version = 4;
    st
}
/// [`req_n`] with `num_frac = out_frac`: version 4 refuses out < num.
fn req_v4(head: u16, n: u32, row_vars: u32, d: Vec<u64>) -> ReqInst {
    let mut r = req_n(head, n, row_vars, d);
    r.p.num_frac = r.p.out_frac;
    r
}

/// The stacked engine takes depth >= LS + 2 = 6: every tree of these layers
/// has at least 6 variables (casts 6 and 8, requant 6 and 8, exp blocks 12,
/// `TabExp` and `Z0` 6, code tables, range table 11).
const NVV: u32 = 6;

fn ex6(heads: usize, log_s: usize, depth: usize) -> ExpLayer {
    ExpLayer {
        log_s,
        depth,
        lb: 6,
        hb: 6,
        span: 11,
        frac: 3,
        max_d: 1 << 20,
        tab: (0..64u64).map(|j| B::from(1500 - 7 * j)).collect(),
        d: vec![Vec::new(); heads],
    }
}

/// Version-4 layers: casts only, requant, exp only, and all three. The
/// batches have 1 to 8 trees, so the stack has pads.
fn cases() -> Vec<Case> {
    let t = 448i128 << 22;
    let (a, k, x3) = (
        inst(cast_kind::N1_WIDE, 0, ocp(22), NVV),
        inst(cast_kind::K, 1, ocp(22), NVV),
        inst(cast_kind::X3, 2, bf(22), NVV),
    );
    let a8 = inst(cast_kind::V, 3, ocp(20), 8);
    let ws_bf = [0, 255, -255, 256, 257, -256, 1 << 40, -(1 << 40), (1 << 62) - 1];
    let ri = req_v4(0, NVV, 3, vec![6, 7, 1, 5, 9, 3, 2, 1 << DMB_T]);
    let mut v: Vec<Case> = vec![
        ("v4_cast_a", v4(layer(vec![a.clone()], RT_T)), vec![wit(&a, &[t, -t, 5, -9], &[])], vec![], None),
        (
            "v4_casts_a_k_x3_v8",
            v4(layer(vec![a.clone(), k.clone(), x3.clone(), a8.clone()], RT_T)),
            vec![
                wit(&a, &[t, -t, 5], &[]),
                wit(&k, &[1, -1, t], &[]),
                wit(&x3, &ws_bf, &[]),
                wit(&a8, &[1 << 20, -(3 << 21), 3, (1 << 27) + 7], &[]),
            ],
            vec![],
            None,
        ),
        (
            "v4_req_cast",
            v4(layer_r(vec![a.clone()], vec![ri.clone()])),
            vec![wit(&a, &[5, -9], &[])],
            vec![rwit(&ri, &[], &[])],
            None,
        ),
    ];
    // T > 32 at depth NVV (k = 6): many casts of the same size.
    let many: Vec<CastInst> = (0..16u16).map(|i| inst(cast_kind::K, 10 + i, ocp(22), NVV)).collect();
    let mw: Vec<CastWitness> = many.iter().map(|c| wit(c, &[1, -1, t, 7 - c.p.instance as i128], &[])).collect();
    v.push(("v4_casts_x16_t_gt32", v4(layer(many, RT_T)), mw, vec![], None));
    let mut ex = ex6(2, 7, 1);
    let ew = honest(&mut ex, 11);
    let est = LayerStmt { layer: 2, rt: RT_T, policy: 0, casts: Vec::new(), reqs: Vec::new(), exp: Some(ex), c2p: false, version: 4 };
    v.push(("v4_exp_h2_s128", est, vec![], vec![], Some(ew)));
    let mut ex = ex6(2, 7, 1);
    let ew = honest(&mut ex, 23);
    let casts = vec![inst(cast_kind::N1_WIDE, 0, ocp(22), NVV), inst(cast_kind::X3, 1, bf(22), NVV)];
    let reqs: Vec<ReqInst> = (0..2).map(|h| req_v4(h as u16, 8, 7, ex.d_rows(h))).collect();
    let wits: Vec<CastWitness> = casts
        .iter()
        .map(|c| {
            let w: Vec<i128> = (0..64).map(|x| (x as i128 - 31) * 977).collect();
            let codes: Vec<usize> = w.iter().map(|&v| c.table.codes_of(v)[0]).collect();
            CastWitness { w: w.iter().map(|&v| embed_i128(v)).collect(), codes, leg_codes: None }
        })
        .collect();
    let rws: Vec<ReqWitness> = reqs
        .iter()
        .map(|r| {
            let z: Vec<i128> = (0..256).map(|x| (x as i128 % 64) * 37 - 1000).collect();
            req_witness(r, RT_T, &z, &r.d, &|_, z, d| honest_sigma_m(z, d))
        })
        .collect();
    let st = LayerStmt { layer: 2, rt: RT_T, policy: 0, casts, reqs, exp: Some(ex), c2p: false, version: 4 };
    v.push(("v4_exp_casts_req", st, wits, rws, Some(ew)));
    v
}

struct Out {
    proof: LayerProof<C3>,
    digest: [u8; 32],
    /// The prover's phase-1 state: its oracle holds the Y commitments the epilogue made.
    ph: Phase1,
}

fn prove(st: &LayerStmt, w: &[CastWitness], r: &[ReqWitness], ew: Option<&ExpWitness>, dev: bool) -> Out {
    let mut ph = phase1_x(st, w, r, ew);
    let claims = claims_for::<C3>(st, w);
    let rclaims = req_claims_for::<C3>(st, r);
    let eclaims = match (st.exp.as_ref(), ew) {
        (Some(ex), Some(e)) => exp_claims::<C3>(ex, e),
        _ => Vec::new(),
    };
    let mut ch = chain_for(C3::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut ch);
    let proof = if dev {
        let mut eng = Eng::new().expect("engine");
        let p = prove_layer_dev(&mut eng, st, &mut ph, w, r, ew, &claims, &rclaims, &eclaims, Cheat::default(), &mut ch)
            .expect("device prover");
        eng.scrub_scratch().expect("scrub check (R-SC3)");
        p
    } else {
        prove_layer_x(st, &mut ph, w, r, ew, &claims, &rclaims, &eclaims, Cheat::default(), &mut ch)
    };
    Out { proof, digest: ch.digest(), ph }
}

/// D2's `LayerV` on the proof, `StmtVerForm` off (see the module header).
fn verify(st: &LayerStmt, w: &[CastWitness], r: &[ReqWitness], ew: Option<&ExpWitness>, p: &LayerProof<C3>, ph: &mut Phase1) -> Result<[u8; 32], Option<Site>> {
    let claims = claims_for::<C3>(st, w);
    let rclaims = req_claims_for::<C3>(st, r);
    let eclaims = match (st.exp.as_ref(), ew) {
        (Some(ex), Some(e)) => exp_claims::<C3>(ex, e),
        _ => Vec::new(),
    };
    let mut vch = RecordingChain::new(chain_for(C3::FIELD_ID, st.policy));
    absorb_p2(st, ph, &mut vch);
    clear_reject();
    let _off = mutate(Site::StmtVerForm);
    match verify_layer(st, &claims, &rclaims, &eclaims, p, &mut vch, &mut ph.oracle) {
        Some(_) => Ok(vch.inner.digest()),
        None => Err(last_reject()),
    }
}

#[test]
fn e1b3_v4_stacked_layer_gate() {
    let _l = super::e1_ft::e1_lock();
    let (mut n_ok, mut n_big) = (0, 0);
    for (name, st, w, r, ew) in cases() {
        println!("E1B3_RUN {name}");
        let reps = 1;
        let want = st.prologue_trees(reps).len() + st.epilogue_trees(reps).len();
        let mut host = prove(&st, &w, &r, ew.as_ref(), false);
        let mut dev = prove(&st, &w, &r, ew.as_ref(), true);
        assert!(dev.proof.prologue.is_empty() && dev.proof.epilogue.is_empty(), "{name}: v3 batch lists must be empty");
        assert_eq!(dev.proof.stacks.len(), want, "{name}: 1 stack per FT batch, prologue then epilogue");
        let (hb, db) = (proof_bytes(&host.proof), proof_bytes(&dev.proof));
        let vref = verify(&st, &w, &r, ew.as_ref(), &host.proof, &mut host.ph);
        println!("E1B3_LAYERV_HOST {name}: {vref:?}");
        assert_eq!(vref, Ok(host.digest), "{name}: setup: LayerV accepts the host harness proof");
        let vh = verify(&st, &w, &r, ew.as_ref(), &dev.proof, &mut dev.ph);
        println!("E1B3_LAYERV {name}: {vh:?}");
        assert_eq!(vh, Ok(dev.digest), "{name}: LayerV accepts the device proof, verifier digest = prover digest");
        assert_eq!(hb, db, "{name}: device proof bytes = host harness bytes");
        assert_eq!(host.digest, dev.digest, "{name}: prover chain digests equal");
        let trees: Vec<usize> = dev.proof.stacks.iter().map(|s| s.roots.len()).collect();
        println!("E1B3_CASE {name}: batches {want} trees {trees:?} bytes {} sha {:.16}", db.len(), sha(&db));
        if name.ends_with("t_gt32") {
            assert!(trees.iter().any(|&t| t > 32), "{name}: a batch with T > 32 trees, got {trees:?}");
            n_big += 1;
        }
        n_ok += 1;
    }
    assert_eq!(n_big, 1, "the T > 32 case ran");
    println!("E1B3_GATE_PASS cases {n_ok}");
}

#[test]
fn e1b3_v4_device_stacks_refuse_tampers_at_their_sites() {
    let _l = super::e1_ft::e1_lock();
    let (name, st, w, r, ew) = cases().into_iter().nth(1).expect("case");
    let mut dev = prove(&st, &w, &r, ew.as_ref(), true);
    assert!(verify(&st, &w, &r, ew.as_ref(), &dev.proof, &mut dev.ph).is_ok(), "{name}: honest twin");
    type T = Box<dyn Fn(&mut LayerProof<C3>)>;
    let rows: Vec<(&str, Site, T)> = vec![
        ("changed un-stack value", Site::FtUnstack, Box::new(|p| p.stacks[0].unstack[0] += C3::one())),
        ("changed child a0", Site::FtLayerRelation, Box::new(|p| p.stacks[0].layers[0].children[0] += C3::one())),
        ("dropped un-stack value", Site::ProofShape, Box::new(|p| {
            p.stacks[0].unstack.pop();
        })),
        ("2 stacks swapped (wrong batch order)", Site::ProofShape, Box::new(|p| p.stacks.swap(0, 1))),
        ("v3 batch list under version 4", Site::ProofShape, Box::new(|p| p.stacks.clear())),
    ];
    for (nm, site, t) in rows {
        // A fresh proof per row: the oracle of the prover state is opened once.
        let mut run = prove(&st, &w, &r, ew.as_ref(), true);
        t(&mut run.proof);
        let got = verify(&st, &w, &r, ew.as_ref(), &run.proof, &mut run.ph);
        println!("E1B3_FORGERY {nm}: {got:?} (expected {site:?})");
        assert_eq!(got, Err(Some(site)), "{nm}: refused at the named site");
    }
}
