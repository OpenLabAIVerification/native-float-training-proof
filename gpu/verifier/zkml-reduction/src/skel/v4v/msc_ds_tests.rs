//! The masked weight DS on the COMPOSED private verifier (statement version
//! 4, mode 7): the driver (`SB14`, `MR14`, `BR14`, `msc/root6`, P2, the layer
//! opening, the claim sink, `O_end`) with 2 masked weight instances on the real
//! port transcript through the E-11 view. The instances are made by ZK7's CPU
//! reference (`MaskedSc`), written with ZK7's wire `put`, read back with the
//! verifier's reader, and verified by `verify_matmul_reduce_w`. The cells are
//! consistent (the weights and the mask blocks sit in the oracles that
//! `prove_end` commits), so an honest closing value opens, and every changed
//! byte of the DS ends at its own site: a named refusal where the check is the
//! verifier's own, the C2' opening of `O_end` where the closing claim carries
//! the tamper (form (b) has no round-sum check).

use super::msc_ds::{self, NAME_AFTER_C, NAME_FUSED, NAME_IN_CLEAR, NAME_NO_MU_T, NAME_OPEN_STMT, NAME_WEIGHT_FINAL};
use super::tests::{cells, ci, f6_of, layer_inputs, stmt, BOUND_T, MODEL_T, SEED};
use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::fasr_next::c2p_verify::prover::{self, Cheat, ClaimIn, CommitIn, LinTermIn, Order};
use crate::fasr_next::c2p_verify::tests::statement_of;
use crate::fasr_next::c2p_verify::verify::{kill as ckill, Rule, SETTLED};
use crate::fasr_next::field::{interp_at, ChallengeField};
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::msc::{self, MscLayout};
use crate::fasr_next::tags::{MSC_ROOT6, SC_FINALS};
use crate::fasr_next::tview::TView;
use crate::goldilocks::{Ext as C, Goldilocks as Bf};
use crate::hash_pcs::{LigeroPcs, LigeroProofExt};
use crate::matmul::EvalClaim;
use crate::proof_wire::ProofWire;
use crate::resident::reduce::{verify_matmul_reduce_w, MatmulReduceProof};
use crate::skel::msc_prove::{eff_from_block, port_mu_t_eps, port_round_challenge, MaskedSc};
use crate::skel::v4drv::{self, EndDoor};
use crate::skel::v4port::{self, Site};
use crate::sumcheck_ext::SumcheckExtProof;
use ark_ff::{One, Zero};
use zkml_verifier::wire::Reader;

const LABEL: &[u8] = b"v4v-msc-ds-t";
const POS: [usize; 3] = [0, 1, 3];
/// Cells of the test MSC slot: 64 blocks, below the pad slot of the test boundary oracle.
const MSC_BASE: u64 = 3072;
const MSC_CELLS: u64 = 1024;

fn to_gf(x: C) -> gf::E {
    let mut b = [0u8; 24];
    x.write_le(&mut b);
    gf::E::from_bytes(&b).unwrap()
}

fn to_pe(x: gf::E) -> C {
    C::read_le(&x.to_bytes()).unwrap()
}

fn lay() -> MscLayout {
    MscLayout::test_slot(MSC_BASE, MSC_CELLS)
}

fn slots() -> Vec<Slot> {
    vec![
        Slot { oracle: 5, name: "down_0".into(), offset: 0, log_size: 5 },
        Slot { oracle: 5, name: "wq_0".into(), offset: 64, log_size: 6 },
        Slot { oracle: 5, name: "embedding".into(), offset: 128, log_size: 5 },
    ]
}

/// 1 masked instance of the test: its site, shape, data and mask blocks.
struct Inst {
    site: Site,
    order: msc_ds::WOrder,
    head: Option<(usize, usize)>,
    na: usize,
    nk: usize,
    nb: usize,
    w_off: u64,
    first: u64,
    a: Vec<u64>,
    w: Vec<u64>,
    blocks: Vec<[u64; 16]>,
}

fn small(seed: u64, n: usize) -> Vec<u64> {
    prover::splitmix(seed, n).into_iter().map(|f| f.to_u64() % 1000).collect()
}

fn block(seed: u64) -> [u64; 16] {
    let w = prover::splitmix(seed, 9);
    let mut b = [0u64; 16];
    for e in 0..3 {
        for t in 0..3 {
            b[POS[e] + 4 * t] = w[3 * e + t].to_u64();
        }
    }
    b
}

fn instances() -> Vec<Inst> {
    let (na, nk, nb) = (2usize, 3usize, 2usize);
    let mk = |site, head, w_off, first, seed: u64| Inst {
        site,
        order: msc_ds::WOrder::ColsFirst,
        head,
        na,
        nk,
        nb,
        w_off,
        first,
        a: small(seed, 1 << (na + nk)),
        w: small(seed + 1, 1 << (nk + nb)),
        blocks: (0..nk as u64).map(|j| block(seed + 10 + j)).collect(),
    };
    // down_0 whole slot; head 1 of 2 of wq_0 (sub-slot 2^5 at 64 + 32); the
    // embed gather's order [g | r_k] on the embedding slot.
    let mut emb = mk(Site::Embed, None, 128, 2 * nk as u64, 300);
    emb.order = msc_ds::WOrder::ContractedFirst;
    vec![mk(Site::Down, None, 0, 0, 100), mk(Site::Wq, Some((1, 2)), 96, nk as u64, 200), emb]
}

fn eq_tab(pt: &[C]) -> Vec<C> {
    let mut e = vec![C::one()];
    for (i, z) in pt.iter().enumerate() {
        let n = 1usize << i;
        e.resize(2 * n, C::zero());
        for x in 0..n {
            let v = e[x];
            e[x + n] = v * *z;
            e[x] = v * (C::one() - *z);
        }
    }
    e
}

fn fold(v: &[C], r: C) -> Vec<C> {
    (0..v.len() / 2).map(|p| v[2 * p] + r * (v[2 * p + 1] - v[2 * p])).collect()
}

/// Index of `W[k][j]` in the instance's weight cells: the slot's MLE order.
fn w_at(inst: &Inst, k: usize, j: usize) -> usize {
    match inst.order {
        msc_ds::WOrder::ColsFirst => k * (1usize << inst.nb) + j,
        msc_ds::WOrder::ContractedFirst => j * (1usize << inst.nk) + k,
    }
}

/// The honest prover of 1 instance on `tp`: the proof, the claim it answers
/// and the closing claim the prover derives.
fn prove_ds(tp: &mut Transcript, inst: &Inst, rpt: &[C]) -> (MatmulReduceProof, EvalClaim<C>, msc::LinClaim<C>) {
    let (rows, kk, cols) = (1usize << inst.na, 1usize << inst.nk, 1usize << inst.nb);
    let (rj, ri) = rpt.split_at(inst.nb);
    let (ei, ej) = (eq_tab(ri), eq_tab(rj));
    let base = |v: u64| C::from_base(Bf::from(v));
    let mut f: Vec<C> = (0..kk).map(|k| (0..rows).fold(C::zero(), |s, i| s + ei[i] * base(inst.a[i * kk + k]))).collect();
    let mut g: Vec<C> = (0..kk).map(|k| (0..cols).fold(C::zero(), |s, j| s + ej[j] * base(inst.w[w_at(inst, k, j)]))).collect();
    let mu = f.iter().zip(&g).fold(C::zero(), |s, (x, y)| s + *x * *y);
    let effs: Vec<[C; 3]> = inst
        .blocks
        .iter()
        .map(|b| {
            let cells: [Bf; 16] = std::array::from_fn(|i| Bf::from(b[i]));
            eff_from_block::<C>(&cells)
        })
        .collect();
    let mu_t = MaskedSc::<C>::mu_t(&effs);
    let eps = port_mu_t_eps(tp, mu_t);
    let mut sc = MaskedSc::new(effs, eps);
    let (mut polys, mut pt, mut v) = (Vec::new(), Vec::new(), C::zero());
    for _ in 0..inst.nk {
        let half = f.len() / 2;
        let mut gv = [C::zero(); 3];
        for (t, gt) in gv.iter_mut().enumerate() {
            let tt = C::from_base(Bf::from(t as u64));
            for p in 0..half {
                *gt += (f[2 * p] + tt * (f[2 * p + 1] - f[2 * p])) * (g[2 * p] + tt * (g[2 * p + 1] - g[2 * p]));
            }
        }
        let h = sc.round(gv);
        let r = port_round_challenge(tp, &h);
        v = interp_at(&h, r).unwrap();
        sc.fold(r);
        f = fold(&f, r);
        g = fold(&g, r);
        polys.push(h);
        pt.push(r);
    }
    let c = f[0];
    absorb_ext(&mut TView::new(tp), SC_FINALS, &[c]);
    let rjv = rj.to_vec();
    let w_log = (inst.nb + inst.nk) as u32;
    let order = inst.order;
    let wpt = move |g: &[C]| -> Vec<C> {
        match order {
            msc_ds::WOrder::ColsFirst => rjv.iter().chain(g).copied().collect(),
            msc_ds::WOrder::ContractedFirst => g.iter().chain(&rjv).copied().collect(),
        }
    };
    let closing = MaskedSc::<C>::closing(eps, &pt, c, v, MSC_BASE, inst.first, inst.w_off, w_log, &wpt).expect("closing terms");
    let pf = MatmulReduceProof { sumcheck: SumcheckExtProof { round_polys: polys }, a_final: c, b_final: C::zero(), mu_t: Some(mu_t), masked: None };
    (pf, EvalClaim { point: rpt.to_vec(), value: mu }, closing)
}

fn end_chain_() -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-test", 1, FIELD_GF3, &[0; 32])
}

fn layer_chain(t: &[u8; 32], st: &V4Stmt) -> Blake3Chain {
    let mut h = blake3::Hasher::new();
    h.update(b"v4v-msc-ds/pd");
    h.update(t);
    Blake3Chain::new_versioned(4, crate::skel::full::FULL_LABEL, st.hiding.0, FIELD_GF3, h.finalize().as_bytes())
}

/// What the honest prover wrote and the verifier is given.
struct World {
    st: V4Stmt,
    sec: Vec<u8>,
    layer: (Statement, Vec<Commitment>, Vec<Vec<Claim>>),
    singles: Vec<Claim>,
    insts: Vec<Inst>,
    claims: Vec<EvalClaim<C>>,
    proofs: Vec<MatmulReduceProof>,
    closings: Vec<msc::LinClaim<C>>,
}

fn world() -> World {
    // Test shapes sit below the H1-K3E floor (as the other mode 7 tests of this module).
    let _scope = ckill::off_rule(Rule::Scope);
    v4port::force(Some(true));
    let insts = instances();
    let mode = MODE_H1K3E;
    let mut mcells = cells(0xE5, MODEL_T.0, MODEL_T.1, mode, 5);
    let mut bcells = cells(0xE6, BOUND_T.0, BOUND_T.1, mode, 6);
    for i in &insts {
        let cols = 1usize << i.nb;
        for k in 0..1usize << i.nk {
            for j in 0..cols {
                let x = w_at(i, k, j);
                mcells[i.w_off as usize + x] = gf::F::from_canonical(i.w[x]).unwrap();
            }
        }
        for (j, b) in i.blocks.iter().enumerate() {
            for (p, v) in b.iter().enumerate() {
                bcells[(MSC_BASE + 16 * (i.first + j as u64)) as usize + p] = gf::F::from_canonical(*v).unwrap();
            }
        }
    }
    let ins = vec![
        CommitIn { log_n: MODEL_T.0, log_m: MODEL_T.1, layer: END_LAYER_FIELD, oracle: 5, mode, cells: mcells },
        CommitIn { log_n: BOUND_T.0, log_m: BOUND_T.1, layer: END_LAYER_FIELD, oracle: 6, mode, cells: bcells },
    ];
    let cl = vec![vec![], vec![ci(0, 11, 3), ci(2048, 10, 4)]];
    let st = stmt((1, 128, 1), 1, mode, None);
    // The roots do not read the transcript or the linear claims.
    let dry = prover::prove_end(&mut end_chain_(), &SETTLED, &ins, &cl, &[], &SEED, Order::Whir, Cheat::None);
    let head = f6_of(&st, vec![Vec::new()], dry.cs[0].root, dry.cs[1].root, Some(dry.cs[2].root), Vec::new());
    let vh = V4Verifier::new(st.clone(), &put_f6(&head), Doors::TestShapes).unwrap();
    let mut tp = Transcript::new(LABEL);
    tp.absorb_bytes(&st.sb14());
    tp.absorb_bytes(&vh.model_record().bytes());
    tp.absorb_bytes(&vh.boundary_record().bytes());
    TView::new(&mut tp).absorb(MSC_ROOT6, &dry.cs[1].root);
    let (lins, lcl) = layer_inputs(0, mode);
    let mut ch = layer_chain(&tp.digest(), &st);
    let pr = prover::prove(&mut ch, &SETTLED, &lins, &lcl, &SEED, Order::Whir, Cheat::None);
    let layer = (statement_of(&SETTLED, &pr.cs), pr.cs.clone(), pr.claims.clone());
    let (mut claims, mut proofs, mut closings) = (Vec::new(), Vec::new(), Vec::new());
    for (n, i) in insts.iter().enumerate() {
        let rpt: Vec<C> = ci(0, (i.nb + i.na) as u32, 0x40 + n as u64).point.into_iter().map(to_pe).collect();
        let (pf, c, cls) = prove_ds(&mut tp, i, &rpt);
        proofs.push(pf);
        claims.push(c);
        closings.push(cls);
    }
    let lin_in: Vec<Vec<LinTermIn>> = closings
        .iter()
        .map(|m| {
            m.terms
                .iter()
                .map(|t| LinTermIn {
                    x: (t.oracle - 5) as usize,
                    slot: ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.iter().map(|x| to_gf(*x)).collect() },
                    coef: to_gf(t.coef),
                })
                .collect()
        })
        .collect();
    let end = prover::prove_end(&mut end_chain_(), &SETTLED, &ins, &cl, &lin_in, &SEED, Order::Whir, Cheat::None);
    assert_eq!(end.cs.iter().map(|c| c.root).collect::<Vec<_>>(), dry.cs.iter().map(|c| c.root).collect::<Vec<_>>(), "roots do not move");
    // The world is consistent: the prover's opened value of each closing claim is the DS chain's value.
    for m in &closings {
        let enc = m.canonical().encode();
        let k = end.lin.iter().position(|c| c.bytes()[..c.bytes().len() - 24] == enc[..enc.len() - 24]).expect("same terms");
        assert_eq!(to_pe(end.lin[k].value), m.value, "closing value = the opened value");
    }
    let sec = put_f6(&f6_of(&st, vec![pr.proof.clone()], end.cs[0].root, end.cs[1].root, Some(end.cs[2].root), end.proof.clone()));
    v4port::force(None);
    World { st, sec, layer, singles: end.claims[1].clone(), insts, claims, proofs, closings }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tamper {
    None,
    MuT,
    Round,
    Final,
}

fn wire_of(pf: &MatmulReduceProof) -> Vec<u8> {
    let mut b = Vec::new();
    pf.put(&mut b);
    b
}

/// 1 run of the verifier body on the composed private statement.
fn run(w: &World, tamper: Tamper, f: impl FnOnce(&World, &mut Transcript) -> Option<()>) -> Result<[u8; 32], Refused> {
    let _scope = ckill::off_rule(Rule::Scope);
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes)?;
    v4port::force(Some(true));
    v4drv::install(v);
    msc_ds::begin_with(lay(), slots());
    let r = body(w, tamper, f);
    v4port::force(None);
    v4drv::take();
    r
}

fn fail(what: &str) -> Refused {
    v4drv::refusal().unwrap_or_else(|| Refused { site: V4Site::Input, why: format!("{what}: no refusal kept") })
}

fn body(w: &World, tamper: Tamper, f: impl FnOnce(&World, &mut Transcript) -> Option<()>) -> Result<[u8; 32], Refused> {
    let mut t = Transcript::new(LABEL);
    v4drv::absorb_sb14_with(&mut t, Some(&w.st.sb14())).ok_or_else(|| fail("sb14"))?;
    v4drv::absorb_mr14(&mut t).ok_or_else(|| fail("mr14"))?;
    v4drv::absorb_br14(&mut t).ok_or_else(|| fail("br14"))?;
    v4drv::p2(0).ok_or_else(|| fail("p2"))?;
    v4drv::begin(0).ok_or_else(|| fail("begin"))?;
    v4port::set_layer(0);
    let mut ch = layer_chain(&t.digest(), &w.st);
    f(w, &mut t).ok_or_else(|| fail("ds"))?;
    let (lst, lcs, lcl) = w.layer.clone();
    v4drv::finish_layer(0, &mut ch, &lst, &lcs, &lcl).ok_or_else(|| fail("layer"))?;
    for c in &w.singles {
        v4drv::with(|v| v.claim(ORACLE_BOUNDARY, c.clone())).ok_or_else(|| fail("single"))?;
    }
    let door = EndDoor { p: SETTLED, shapes: (MODEL_T, BOUND_T), chain: end_chain_(), want: None };
    let _ = tamper;
    v4drv::end_test(&mut t, door).ok_or_else(|| fail("end"))
}

/// The verifier arm of `i`: the port matmul arm, or the masked DS at the
/// embed gather's order (its caller is `verify_embed_gather_inner`).
fn verify_any(i: &Inst, c: &EvalClaim<C>, t: &mut Transcript, pf: &MatmulReduceProof) -> Option<(EvalClaim<C>, EvalClaim<C>)> {
    match i.order {
        msc_ds::WOrder::ColsFirst => verify_matmul_reduce_w(i.site, i.head, i.na, i.nk, i.nb, c, t, pf),
        msc_ds::WOrder::ContractedFirst => {
            let m = msc_ds::Masked { mu_t: pf.mu_t, rounds: &pf.sumcheck, c: pf.a_final, w_final: pf.b_final };
            msc_ds::verify_masked_ds(i.site, i.head, i.na, i.nk, i.nb, i.order, c, t, &m)
        }
    }
}

/// The DS of every instance through the wire and the verifier, with `tamper` on instance 0.
fn ds_all(tamper: Tamper) -> impl FnOnce(&World, &mut Transcript) -> Option<()> {
    move |w, t| {
        let pcs = LigeroPcs { queries: 8 };
        let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
        for (n, i) in w.insts.iter().enumerate() {
            let mut pf = MatmulReduceProof {
                sumcheck: SumcheckExtProof { round_polys: w.proofs[n].sumcheck.round_polys.clone() },
                a_final: w.proofs[n].a_final,
                b_final: C::zero(),
                mu_t: w.proofs[n].mu_t,
                masked: None,
            };
            if n == 0 {
                match tamper {
                    Tamper::MuT => pf.mu_t = Some(pf.mu_t.unwrap() + C::one()),
                    Tamper::Round => pf.sumcheck.round_polys[1][0] += C::one(),
                    Tamper::Final => pf.a_final += C::one(),
                    Tamper::None => {}
                }
            }
            // ZK7's writer, the verifier's reader.
            let b = wire_of(&pf);
            let mut r = Reader::new(&b);
            let got = MatmulReduceProof::get_w(&mut r).expect("the masked layout parses");
            assert_eq!(r.remaining(), 0, "the masked instance has no byte after c");
            assert!(got.b_final.is_zero() && got.mu_t == pf.mu_t && got.a_final == pf.a_final, "round trip");
            let (a, wc) = verify_any(i, &w.claims[n], t, &got)?;
            assert_eq!((a.point.len(), a.value), (i.nk + i.na, pf.a_final), "the activation claim at [g, r_i]");
            assert!(wc.point.is_empty() && wc.value.is_zero(), "no weight claim exists");
            assert!(v4port::open(&pcs, i.site, &v4port::placeholder(), &wc.point, wc.value, &empty, i.nb + i.nk, t), "the weight site takes the placeholder");
        }
        Some(())
    }
}

fn site_of(r: &Result<[u8; 32], Refused>) -> Option<V4Site> {
    r.as_ref().err().map(|e| e.site.clone())
}

fn why_of(r: &Result<[u8; 32], Refused>) -> String {
    r.as_ref().err().map_or_else(|| "ACCEPT".into(), |e| e.why.clone())
}

#[test]
fn honest_masked_layer_is_accepted_and_its_closings_are_the_provers() {
    let w = world();
    let r = run(&w, Tamper::None, |w, t| {
        ds_all(Tamper::None)(w, t)?;
        // The verifier's own closing claims equal the prover's, in order, and 3 x 3 rounds are counted.
        assert_eq!(msc_ds::rounds_used(), 9);
        assert_eq!(msc_ds::claims(), w.closings);
        Some(())
    });
    println!("ZKV2 composed private 1-layer, 3 masked weight DS (1 at the embed order), O_end mode 7: {}", r.as_ref().map_or_else(|e| e.line(), |d| format!("ACCEPT {:02x}{:02x}", d[0], d[1])));
    r.expect("honest private layer");
}

#[test]
fn a_changed_mu_t_round_or_final_is_refused_at_the_closing_opening() {
    let w = world();
    for tamper in [Tamper::MuT, Tamper::Round, Tamper::Final] {
        let r = run(&w, tamper, ds_all(tamper));
        println!("ZKV2 {tamper:?}: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
        assert!(matches!(site_of(&r), Some(V4Site::C2p(cv::Site::ScReduce))), "{tamper:?}: {}", why_of(&r));
    }
}

#[test]
fn an_instance_without_mu_t_or_with_a_weight_final_is_refused_by_name() {
    let w = world();
    let mut no_mu = MatmulReduceProof { sumcheck: SumcheckExtProof { round_polys: w.proofs[0].sumcheck.round_polys.clone() }, a_final: w.proofs[0].a_final, b_final: C::zero(), mu_t: None, masked: None };
    let r = run(&w, Tamper::None, |w, t| {
        let i = &w.insts[0];
        verify_matmul_reduce_w(i.site, i.head, i.na, i.nk, i.nb, &w.claims[0], t, &no_mu).map(|_| ())
    });
    println!("ZKV2 no mu_t: {}", why_of(&r));
    assert!(why_of(&r).contains(NAME_NO_MU_T));
    no_mu.mu_t = w.proofs[0].mu_t;
    no_mu.b_final = C::one();
    let r = run(&w, Tamper::None, |w, t| {
        let i = &w.insts[0];
        verify_matmul_reduce_w(i.site, i.head, i.na, i.nk, i.nb, &w.claims[0], t, &no_mu).map(|_| ())
    });
    println!("ZKV2 weight final: {}", why_of(&r));
    assert!(why_of(&r).contains(NAME_WEIGHT_FINAL));
}

#[test]
fn bytes_after_c_and_an_appended_weight_final_are_refused_by_name() {
    let w = world();
    v4port::force(Some(true));
    let b = wire_of(&w.proofs[0]);
    assert!(msc_ds::parse_masked_instance(&b).is_ok(), "the honest instance parses exactly");
    // 1 E after c is a weight-side final.
    let mut wf = b.clone();
    wf.extend_from_slice(&[0u8; 24]);
    let e = msc_ds::parse_masked_instance(&wf).err().expect("refused");
    println!("ZKV2 weight final appended: {}", e.line());
    assert!(e.why.contains(NAME_WEIGHT_FINAL));
    // 1 byte after c.
    let mut x = b.clone();
    x.push(1);
    let e = msc_ds::parse_masked_instance(&x).err().expect("refused");
    println!("ZKV2 1 byte after c: {}", e.line());
    assert!(e.why.contains(NAME_AFTER_C), "{}", e.why);
    // A cut instance is a parse refusal, never a panic.
    assert!(msc_ds::parse_masked_instance(&b[..b.len() - 1]).is_err());
    // In a stream the bytes shift the next instance: the pair no longer verifies.
    let mut stream = wf;
    stream.extend_from_slice(&wire_of(&w.proofs[1]));
    let mut r = Reader::new(&stream);
    let first = MatmulReduceProof::get_masked(&mut r).unwrap();
    let second = MatmulReduceProof::get_masked(&mut r);
    assert!(first.mu_t.is_some());
    assert!(second.is_err() || r.remaining() != 0 || second.unwrap().a_final != w.proofs[1].a_final, "the shifted stream does not read as the honest pair");
    v4port::force(None);
}

#[test]
fn the_open_arm_is_unchanged_and_the_masked_arm_needs_its_roots_first() {
    let w = world();
    // No private-weights arm: the open verifier runs, and a masked proof is refused.
    msc_ds::clear();
    let i = &w.insts[0];
    let mut t = Transcript::new(LABEL);
    assert!(NAME_OPEN_STMT.len() > 0);
    assert!(verify_matmul_reduce_w(i.site, i.head, i.na, i.nk, i.nb, &w.claims[0], &mut t, &w.proofs[0]).is_none(), "{NAME_OPEN_STMT}");
    // Before BR14 the masked DS is refused by name (every challenge asks for both roots).
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes).unwrap();
    v4port::force(Some(true));
    v4drv::install(v);
    msc_ds::begin_with(lay(), slots());
    v4port::set_layer(0);
    let mut t = Transcript::new(LABEL);
    assert!(verify_matmul_reduce_w(i.site, i.head, i.na, i.nk, i.nb, &w.claims[0], &mut t, &w.proofs[0]).is_none());
    let why = v4drv::refusal().map(|r| r.why).unwrap_or_default();
    println!("ZKV2 DS before BR14: {why}");
    assert!(why.contains(NAME_ROOTS_FIRST), "{why}");
    v4port::force(None);
    v4drv::take();
}

#[test]
fn a_weight_claim_in_clear_and_a_fused_batch_are_refused_by_name() {
    let w = world();
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes).unwrap();
    v4port::force(Some(true));
    v4drv::install(v);
    msc_ds::begin_with(lay(), slots());
    v4port::set_layer(0);
    let pcs = LigeroPcs { queries: 8 };
    let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let mut t = Transcript::new(LABEL);
    // A real (non-placeholder) claim on a weight site, and on the head and embed sites that have no masked form yet.
    let pt: Vec<C> = ci(0, 5, 9).point.into_iter().map(to_pe).collect();
    for site in [Site::Down, Site::Unembed, Site::Embed] {
        assert!(!v4port::open(&pcs, site, &v4port::placeholder(), &pt, C::one(), &empty, 5, &mut t));
    }
    let why = v4port::end().unwrap_err();
    println!("ZKV2 weight claim in clear: {why}");
    assert!(why.contains(NAME_IN_CLEAR));
    // The fused head batch of the open profile must not come with a private statement.
    use crate::resident::attn::sound::{FusedHeadOpening, FusedWeightOpenings};
    use crate::stark::attn::ext::BatchNMultiProofExt;
    use crate::sumcheck_ext::BatchInstancesExtProof;
    let mk = |full: bool| FusedHeadOpening {
        batch: BatchNMultiProofExt {
            batch: BatchInstancesExtProof { round_polys: if full { vec![[C::one(); 3]] } else { Vec::new() }, f_finals: Vec::new(), g_finals: Vec::new() },
        },
        open: LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()),
    };
    let ok = FusedWeightOpenings { wq: mk(false), wo: mk(false), wk: mk(false), wv: mk(false) };
    assert!(msc_ds::fused_is_empty(&ok).is_ok());
    let bad = FusedWeightOpenings { wq: mk(false), wo: mk(false), wk: mk(true), wv: mk(false) };
    let e = msc_ds::fused_is_empty(&bad).unwrap_err();
    println!("ZKV2 fused batch: {}", e.line());
    assert!(e.why.contains(NAME_FUSED) && e.why.contains("wk"));
    v4port::force(None);
    v4drv::take();
}

/// The instances as one stream (as the file holds them): `extra` bytes follow instance 0.
fn ds_stream(extra: Vec<u8>) -> impl FnOnce(&World, &mut Transcript) -> Option<()> {
    move |w, t| {
        let mut stream = Vec::new();
        for (n, p) in w.proofs.iter().enumerate() {
            stream.extend_from_slice(&wire_of(p));
            if n == 0 {
                stream.extend_from_slice(&extra);
            }
        }
        let mut r = Reader::new(&stream);
        for (n, i) in w.insts.iter().enumerate() {
            let got = MatmulReduceProof::get_w(&mut r).ok()?;
            verify_any(i, &w.claims[n], t, &got)?;
        }
        (r.remaining() == 0).then_some(())
    }
}

#[test]
fn bytes_after_c_inside_the_stream_do_not_verify() {
    let w = world();
    // No extra byte: the stream reads as the honest pair and the layer is accepted.
    let r = run(&w, Tamper::None, ds_stream(Vec::new()));
    println!("ZKV2 stream, no extra byte: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
    r.expect("the honest stream");
    for (what, extra) in [("1 byte", vec![7u8]), ("a weight final (24 bytes)", vec![3u8; 24])] {
        let r = run(&w, Tamper::None, ds_stream(extra));
        println!("ZKV2 stream, {what} after c of instance 0: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
        assert!(r.is_err(), "{what}: the shifted stream must not verify");
    }
}

/// E-18 T6 (C2-4): a port joined opening after O_end's T2 is refused by name
/// ("claim after the proof-end opening"), on the composed private verifier.
#[test]
fn t6_a_joined_opening_after_o_end_is_refused_by_name() {
    use crate::skel::v4port::{open_joined, Joined};
    let w = world();
    let _scope = ckill::off_rule(Rule::Scope);
    let v = V4Verifier::new(w.st.clone(), &w.sec, Doors::TestShapes).unwrap();
    v4port::force(Some(true));
    v4drv::install(v);
    msc_ds::begin_with(lay(), slots());
    body(&w, Tamper::None, ds_all(Tamper::None)).expect("honest private layer and O_end");
    let pcs = LigeroPcs { queries: 8 };
    let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let z: Vec<C> = ci(0, 13, 0x77).point.into_iter().map(to_pe).collect();
    let mut t = Transcript::new(LABEL);
    assert!(!open_joined(&pcs, Joined::RowScale, &v4port::placeholder(), &z, C::one(), &empty, 13, &mut t));
    let why = v4drv::refusal().map(|r| r.why).unwrap_or_default();
    println!("ZKV2 T6 joined opening after O_end: {why}");
    assert_eq!(why, NAME_CLAIM_AFTER);
    v4port::force(None);
    v4drv::take();
}

// ---- T4 CC-34 composed: the client verifier cuts a C2' leaf list.

/// The layer's C2' wire and its byte layout, read at the chain the body makes.
fn t4_layer_layout(w: &World) -> (Vec<u8>, crate::fasr_next::c2p_verify::verify::Layout) {
    let f = parse_f6(&w.sec, &w.st).expect("honest container");
    let wire = f.entries[0].c2p.as_ref().expect("c2p part").opening.clone();
    let mut lay = crate::fasr_next::c2p_verify::verify::Layout::default();
    let mut slot = None;
    let r = run(w, Tamper::None, |w, t| {
        let mut ch = layer_chain(&t.digest(), &w.st);
        let (lst, lcs, lcl) = w.layer.clone();
        slot = Some(crate::fasr_next::c2p_verify::verify::verify_rec(&mut ch, &lst, &lst.params, &lcs, &lcl, &wire, Some(&mut lay)));
        ds_all(Tamper::None)(w, t)
    });
    assert!(slot.expect("closure ran").is_ok(), "layout read on the honest wire");
    r.expect("honest private layer");
    (wire, lay)
}

fn t4_with_wire(f: impl Fn(&mut Vec<u8>, &crate::fasr_next::c2p_verify::verify::Layout)) -> Result<[u8; 32], Refused> {
    let w0 = world();
    let (wire, lay) = t4_layer_layout(&w0);
    let mut fs = parse_f6(&w0.sec, &w0.st).unwrap();
    let mut b = wire.clone();
    f(&mut b, &lay);
    fs.entries[0].c2p.as_mut().unwrap().opening = b;
    let mut w = world();
    w.sec = put_f6(&fs);
    run(&w, Tamper::None, ds_all(Tamper::None))
}

#[test]
fn t4_cc34c_honest_layer_wire_is_accepted_and_the_lists_are_counted() {
    let r = t4_with_wire(|b, lay| {
        let n0: usize = lay.base.iter().map(|l| l.len()).sum();
        let nt: usize = lay.tail.iter().map(|l| l.len()).sum();
        println!("T4 CC-34c honest: wire {} B, round-0 leaves {n0} (lists {:?}), tail leaves {nt} (lists {:?})", b.len(), lay.base.iter().map(|l| l.len()).collect::<Vec<_>>(), lay.tail.iter().map(|l| l.len()).collect::<Vec<_>>());
        assert!(n0 > 0 && nt > 0, "nonzero lists");
    });
    println!("T4 CC-34c honest: {}", r.as_ref().map_or_else(|e| e.line(), |d| format!("ACCEPT {:02x}{:02x}", d[0], d[1])));
    r.expect("honest accepts");
}

#[test]
fn t4_cc34c_round0_leaf_list_cut_by_one_is_refused() {
    let r = t4_with_wire(|b, lay| {
        let x = lay.base.len() - 1;
        let o = lay.base[x].last().expect("a leaf").1;
        b.drain(o..o + lay.base_leaf[x]);
    });
    let e = r.expect_err("a cut round-0 list must be refused");
    println!("T4 CC-34c round-0 cut: {}", e.line());
    assert!(matches!(e.site, V4Site::C2p(cv::Site::BaseOpen)), "{}", e.line());
    assert!(e.why.contains("path"), "{}", e.line());
}

#[test]
fn t4_cc34c_tail_leaf_list_cut_by_one_is_refused() {
    let r = t4_with_wire(|b, lay| {
        let g = lay.tail.len() - 1;
        let o = lay.tail[g].last().expect("a leaf").1;
        b.drain(o..o + lay.tail_leaf[g]);
    });
    let e = r.expect_err("a cut tail list must be refused");
    println!("T4 CC-34c tail cut: {}", e.line());
    assert!(matches!(e.site, V4Site::C2p(cv::Site::Shape)), "{}", e.line());
    assert!(e.why.contains("too few bytes for tail opening"), "{}", e.line());
}

/// Same length as the honest wire: the last record of the last tail list is
/// overwritten, so only the tail path check (TailOpen) can catch it.
#[test]
fn t4_cc34c_tail_leaf_zeroed_equal_length_is_refused_at_tail_path() {
    let r = t4_with_wire(|b, lay| {
        let g = lay.tail.len() - 1;
        let o = lay.tail[g].last().expect("a leaf").1;
        let n = lay.tail_leaf[g];
        let before = b.len();
        // keep the salt and the body (limbs stay < p); flip the last path byte
        b[o + n - 1] ^= 1;
        assert_eq!(b.len(), before);
    });
    let e = r.expect_err("an altered tail leaf of equal length must be refused");
    println!("T4 CC-34c tail path flip (equal length): {}", e.line());
    assert!(matches!(e.site, V4Site::C2p(cv::Site::TailOpen)), "{}", e.line());
    assert!(e.why.contains("path"), "{}", e.line());
}

/// The honest query lists have the sizes the settled schedule derives.
#[test]
fn t4_cc34c_honest_list_sizes_follow_the_schedule() {
    let w0 = world();
    let (_wire, lay) = t4_layer_layout(&w0);
    let p = crate::fasr_next::c2p_verify::verify::SETTLED;
    let t0 = crate::fasr_next::c2p_verify::verify::query_count(p.sec_bits, p.rate0) as usize;
    let tt = crate::fasr_next::c2p_verify::verify::query_count(p.sec_bits, p.rate_tail) as usize;
    println!("T4 CC-34c schedule: t0 {t0} t_tail {tt}; base list sizes {:?}; tail tq sizes {:?}", lay.base.iter().map(|l| l.len()).collect::<Vec<_>>(), lay.tq.iter().map(|l| l.len()).collect::<Vec<_>>());
    assert!(t0 > 0 && tt > 0 && !lay.tq.is_empty());
    assert!(lay.tq.iter().all(|l| l.len() == tt), "every tail group draws t_tail queries");
    assert!(lay.base.iter().all(|l| !l.is_empty() && l.len() <= t0));
}

/// M-X49 runtime plants: the same build, the guard switched off at run time
/// (verify::kill, test builds). Each arm must lose its named refusal.
fn t4_plant_arm(site: crate::fasr_next::c2p_verify::verify::Site, f: impl Fn(&mut Vec<u8>, &crate::fasr_next::c2p_verify::verify::Layout)) -> Result<[u8; 32], Refused> {
    let _off = crate::fasr_next::c2p_verify::verify::kill::off(site);
    t4_with_wire(f)
}

#[test]
fn t4_cc34c_plant_tail_open_off_loses_the_tail_path_refusal() {
    let r = t4_plant_arm(cv::Site::TailOpen, |b, lay| {
        let g = lay.tail.len() - 1;
        let o = lay.tail[g].last().expect("a leaf").1;
        b[o + lay.tail_leaf[g] - 1] ^= 1;
    });
    println!("T4 CC-34c PLANT TailOpen off, path flip: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
    assert!(r.is_ok(), "with TailOpen off the equal-length flip must be accepted");
}

#[test]
fn t4_cc34c_plant_base_open_off_loses_the_round0_refusal() {
    let r = t4_plant_arm(cv::Site::BaseOpen, |b, lay| {
        let x = lay.base.len() - 1;
        let o = lay.base[x].last().expect("a leaf").1;
        b.drain(o..o + lay.base_leaf[x]);
    });
    println!("T4 CC-34c PLANT BaseOpen off, round-0 cut: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
    let e = r.expect_err("the cut is still refused by another site");
    assert!(!matches!(e.site, V4Site::C2p(cv::Site::BaseOpen)), "{}", e.line());
}

// ---- T4 CC-34c round 1a: Y1 round-0 equal-length flip, Y3 middle cut and appended record.

fn t4_flip_base(b: &mut Vec<u8>, lay: &crate::fasr_next::c2p_verify::verify::Layout) {
    let x = lay.base.len() - 1;
    let o = lay.base[x].last().expect("a leaf").1;
    let before = b.len();
    b[o + lay.base_leaf[x] - 1] ^= 1;
    assert_eq!(b.len(), before);
}

#[test]
fn t4_cc34c_round0_path_flip_equal_length_is_refused_at_base_path() {
    let r = t4_with_wire(t4_flip_base);
    let e = r.expect_err("an altered round-0 leaf of equal length must be refused");
    println!("T4 CC-34c round-0 path flip (equal length): {}", e.line());
    assert!(matches!(e.site, V4Site::C2p(cv::Site::BaseOpen)), "{}", e.line());
    assert!(e.why.contains("path"), "{}", e.line());
}

#[test]
fn t4_cc34c_plant_base_open_off_accepts_the_round0_path_flip() {
    let r = t4_plant_arm(cv::Site::BaseOpen, t4_flip_base);
    println!("T4 CC-34c PLANT BaseOpen off, round-0 path flip: {}", r.as_ref().map_or_else(|e| e.line(), |_| "ACCEPT".into()));
    assert!(r.is_ok(), "with BaseOpen off the equal-length flip must be accepted");
}

fn t4_refused(tag: &str, site: cv::Site, why: &str, r: Result<[u8; 32], Refused>) {
    let e = r.expect_err("the altered list must be refused");
    println!("T4 CC-34c {tag}: {}", e.line());
    assert!(matches!(&e.site, V4Site::C2p(s) if *s == site), "{}", e.line());
    assert!(e.why.contains(why), "{}", e.line());
}

#[test]
fn t4_cc34c_round0_middle_record_cut_is_refused() {
    t4_refused("round-0 middle cut", cv::Site::BaseOpen, "path", t4_with_wire(|b, lay| {
        let x = lay.base.len() - 1;
        assert!(lay.base[x].len() >= 3, "list long enough for a middle record");
        let o = lay.base[x][lay.base[x].len() / 2].1;
        b.drain(o..o + lay.base_leaf[x]);
    }));
}

#[test]
fn t4_cc34c_round0_appended_record_is_refused() {
    t4_refused("round-0 appended record", cv::Site::TailOpen, "path", t4_with_wire(|b, lay| {
        let x = lay.base.len() - 1;
        let o = lay.base[x].last().expect("a leaf").1;
        let rec: Vec<u8> = b[o..o + lay.base_leaf[x]].to_vec();
        let at = o + lay.base_leaf[x];
        b.splice(at..at, rec);
    }));
}

#[test]
fn t4_cc34c_tail_middle_record_cut_is_refused() {
    t4_refused("tail middle cut", cv::Site::TailOpen, "path", t4_with_wire(|b, lay| {
        let g = lay.tail.len() - 1;
        assert!(lay.tail[g].len() >= 3, "list long enough for a middle record");
        let o = lay.tail[g][lay.tail[g].len() / 2].1;
        b.drain(o..o + lay.tail_leaf[g]);
    }));
}

#[test]
fn t4_cc34c_tail_appended_record_is_refused() {
    t4_refused("tail appended record", cv::Site::Shape, "bytes left over", t4_with_wire(|b, lay| {
        let g = lay.tail.len() - 1;
        let o = lay.tail[g].last().expect("a leaf").1;
        let rec: Vec<u8> = b[o..o + lay.tail_leaf[g]].to_vec();
        let at = o + lay.tail_leaf[g];
        b.splice(at..at, rec);
    }));
}

/// Z2-A1 (C1b, part 13): the masked weight DS on the composed private verifier sends its
/// activation final `c` in clear. At 0xF5 it passes only while part 13 is on CLEAR_AT_C1B; off
/// the list the DS is refused by the name of part 13. 0xF4 and the private byte never read the
/// list. The byte is set inside the body (after SB14), the statement switch stays off, so the
/// test isolates the gate.
#[test]
fn c1b_part_13_wds_act_final_is_refused_by_name_at_0xf5_off_the_list() {
    use crate::resident::reduce::masked_port as mp;
    let w = world();
    let at = |byte: u8| {
        run(&w, Tamper::None, move |w, t| {
            mp::set_statement_byte(byte);
            mp::set_statement(false);
            ds_all(Tamper::None)(w, t)
        })
    };
    let (mut ok, mut refused) = (0usize, 0usize);
    // control: the full list accepts the honest layer at 0xF5
    at(0xF5).expect("honest private layer at 0xF5 on the full list");
    ok += 1;
    {
        let _g = mp::C1bListGuard::without(&[mp::ClearPart::WdsActFinal]);
        let r = at(0xF5);
        assert_eq!(why_of(&r), mp::ClearPart::WdsActFinal.name(), "part 13 off the list at 0xF5");
        refused += 1;
        // the other 12 parts off the list leave the DS alone
        let others: Vec<mp::ClearPart> = mp::ClearPart::ALL.into_iter().filter(|p| *p != mp::ClearPart::WdsActFinal).collect();
        drop(_g);
        let _g2 = mp::C1bListGuard::without(&others);
        at(0xF5).expect("the 12 other parts off the list do not touch the DS");
        ok += 1;
        drop(_g2);
        // 0xF4 and the private byte 0x04 with part 13 off: accepted
        let _g3 = mp::C1bListGuard::without(&[mp::ClearPart::WdsActFinal]);
        at(0xF4).expect("0xF4 ignores CLEAR_AT_C1B");
        at(0x04).expect("0x04 ignores CLEAR_AT_C1B");
        ok += 2;
    }
    mp::set_statement_byte(0);
    mp::set_statement(false);
    assert_eq!((ok, refused), (4, 1));
}
