//! MINPUT composed tests of form (b), class B (P-PROOF-481): a masked final read
//! as the input claim of a later masked unit of the same layer. The arms run
//! under a layer, the layer list is built from their closings and
//! `bind_port_closings` (the 1-layer verifier's caller) binds it. The toy
//! prover is written from the text: summand eps W prod(f_a + m_a x_t(1-x_t)) + S,
//! and every round eval gains eps o / 2^(j+1) with o = claim - true sum.
//! 1 test per kind family; each has an honest control and a nonzero count.

use super::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::msc::{TieItem, TieKind};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::goldilocks::{Ext as PE, Goldilocks};
use crate::matmul::EvalClaim;
use crate::resident::reduce::masked_arm::MaskRefusal;
use crate::resident::reduce::masked_port::{self as mp, MaskedPort};
use crate::resident::reduce::{
    absorb_row_scales, eq_weights_ext, lift, BatchClaimsProof, MatmulReduceProof, RowscaleReduceProof,
};
use crate::goldilocks::Goldilocks as B;
use crate::skel::mask_slot::{round_frame_cell, scal_group_cell, slot_base};
use crate::sumcheck_ext::SumcheckExtProof;
use ark_ff::{Field, One, Zero};

const LN: u32 = 22;
const LAYER: u32 = 5;

fn b(x: u64) -> PE {
    lift(Goldilocks::from(x))
}
fn mle(tab: &[PE], p: &[PE]) -> PE {
    let mut acc = PE::zero();
    for (x, v) in tab.iter().enumerate() {
        let mut w = PE::one();
        for (i, pi) in p.iter().enumerate() {
            w *= if (x >> i) & 1 == 1 { *pi } else { PE::one() - *pi };
        }
        acc += *v * w;
    }
    acc
}
fn poly(c: &[PE], x: PE) -> PE {
    c.iter().rev().fold(PE::zero(), |a, ci| a * x + *ci)
}
fn bits(x: usize, m: usize) -> Vec<PE> {
    (0..m).map(|i| b(((x >> i) & 1) as u64)).collect()
}
fn table(k: usize, seed: u64) -> Vec<PE> {
    (0..1usize << k).map(|i| b(seed + 13 * (i * i) as u64 + 5 * i as u64)).collect()
}
fn pts(n: usize, seed: u64) -> Vec<PE> {
    (0..n).map(|i| b(seed + 7 * i as u64)).collect()
}
fn t0() -> Transcript {
    Transcript::new(b"minput-formb")
}
fn gf_of(v: PE) -> crate::fasr_next::c2p_verify::gf::E {
    crate::fasr_next::c2p_verify::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[v])).expect("GF(p^3) bytes")
}
fn tail() -> PE {
    let x = PE::basis(1);
    (PE::one() + x) * (PE::one() + x * x)
}
fn name(r: MaskRefusal) -> String {
    r.name().to_string()
}

struct Sent {
    unit: MaskedPort,
    true_sigma: PE,
    g: Vec<PE>,
}

/// Masked prover of sum_x W(x) prod_a f_a(x) = `claim` (form (b) when the true sum differs).
#[allow(clippy::too_many_arguments)]
fn prove_b(t: &mut Transcript, claim: PE, w: &[PE], fs: &[Vec<PE>], ms: &[PE], k: usize, d: usize, seed: u64) -> Sent {
    let ts: Vec<usize> = (0..fs.len()).map(|a| k - 1 - a).collect();
    let mut degs = vec![d; k];
    for &t in &ts {
        degs[t] = d + 1;
    }
    let masks: Vec<Vec<PE>> = degs
        .iter()
        .enumerate()
        .map(|(j, &dj)| (0..=dj).map(|e| b(seed + 31 * (j * 8 + e) as u64)).collect())
        .collect();
    let s_at = |p: &[PE]| p.iter().zip(&masks).fold(PE::zero(), |a, (x, m)| a + poly(m, *x));
    let f_at = |p: &[PE]| {
        fs.iter().zip(ms).zip(&ts).fold(mle(w, p), |acc, ((tb, m), &t)| acc * (mle(tb, p) + *m * p[t] * (PE::one() - p[t])))
    };
    let mu_t = (0..1usize << k).fold(PE::zero(), |a, x| a + s_at(&bits(x, k)));
    let truth = (0..1usize << k).fold(PE::zero(), |a, x| a + f_at(&bits(x, k)));
    let o = claim - truth;
    let mut view = TView::new(t);
    absorb_ext(&mut view, MSC_MU_T, &[mu_t]);
    let eps = PE::challenge(&mut view, MSC_EPS);
    let (mut g, mut rounds) = (Vec::<PE>::new(), Vec::new());
    for j in 0..k {
        let shift = eps * o * PE::from(1u64 << (j + 1)).inverse().expect("2^j");
        let h = |xv: PE| {
            let s = (0..1usize << (k - j - 1)).fold(PE::zero(), |a, y| {
                let mut p = g.clone();
                p.push(xv);
                p.extend(bits(y, k - j - 1));
                a + eps * f_at(&p) + s_at(&p)
            });
            s + shift
        };
        let mut msg = vec![h(b(0))];
        msg.extend((2..=degs[j]).map(|n| h(b(n as u64))));
        absorb_ext(&mut view, SC_ROUND, &msg);
        g.push(PE::challenge(&mut view, SC_CH));
        rounds.push(msg);
    }
    let finals = fs.iter().zip(ms).zip(&ts).map(|((tb, m), &t)| mle(tb, &g) + *m * g[t] * (PE::one() - g[t])).collect();
    Sent { unit: MaskedPort { mu_t, rounds, finals }, true_sigma: s_at(&g), g }
}

/// Per unit, in run order: the toy prover's S(g) and the masks of its finals.
struct Info {
    true_sigma: PE,
    ms: Vec<PE>,
}

#[derive(Clone, Copy, PartialEq)]
enum Tm {
    Honest,
    /// the receiver's input claim value moved by 1 (prover consistent with it)
    ClaimA,
    ClearSrc,
    ClearRecv,
    /// the receiver's true sum differs from sum_i w_i v_i (o not kappa m)
    RecvTable,
    /// the receiver reads the mm final 0 (class A, av_mm.0) where the list names final 1
    Swap,
}

/// A receiver input: (point, sent value a, true value v of the source final).
type Bound = (Vec<PE>, PE, PE);

/// A masked batch unit: clear claims at `clear_pts` (true values), then `bound` if any.
/// Returns (output claim, info, true value of its final).
fn unit_batch(clear_pts: &[Vec<PE>], bound: Option<Bound>, clear: bool, bad: bool, seed: u64) -> Result<(EvalClaim<PE>, Info, PE), String> {
    let n = bound.as_ref().map_or_else(|| clear_pts[0].len(), |x| x.0.len());
    let mut f = table(n, seed);
    if let Some((p, _, v)) = &bound {
        let mut e0 = vec![PE::zero(); f.len()];
        e0[0] = PE::one();
        let d = (*v - mle(&f, p)) * mle(&e0, p).inverse().expect("eq_0");
        f[0] += d;
        if bad {
            f[1] += PE::one();
        }
    }
    let mut claims: Vec<EvalClaim<PE>> = clear_pts.iter().map(|p| EvalClaim { point: p.clone(), value: mle(&f, p) }).collect();
    if let Some((p, a, _)) = bound {
        claims.push(EvalClaim { point: p, value: a });
    }
    let mut tp = t0();
    crate::stark::attn::ext::absorb_eval_claims(&mut tp, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(&mut tp);
    let (mut w, mut pw, mut target) = (vec![PE::zero(); 1 << n], PE::one(), PE::zero());
    for c in &claims {
        for (i, wi) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *wi;
        }
        target += pw * c.value;
        pw *= alpha;
    }
    let ms = vec![b(seed + 5)];
    let s = prove_b(&mut tp, target, &w, &[f.clone()], &ms, n, 2, seed + 1000);
    let p = BatchClaimsProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        f_final: if clear { s.unit.finals[0] } else { PE::zero() },
        masked: Some(s.unit.clone()),
    };
    let out = mp::batch(n, &claims, &mut t0(), &p).map_err(|e| e.why)?;
    Ok((out, Info { true_sigma: s.true_sigma, ms }, mle(&f, &s.g)))
}

/// A masked rowscale unit on `point` (column vars first, `nc` of them).
fn unit_rowscale(point: Vec<PE>, nc: usize, bound: Option<(PE, PE)>, clear: bool, bad: bool, seed: u64) -> Result<(EvalClaim<PE>, Info, PE), String> {
    let nr = point.len() - nc;
    let scale: Vec<B> = (0..1usize << nr).map(|i| Goldilocks::from(2 + 3 * i as u64)).collect();
    let u: Vec<PE> = eq_weights_ext(&point[nc..]).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let dot = |x: &[PE]| u.iter().zip(x).fold(PE::zero(), |a, (p, q)| a + *p * *q);
    let mut x = table(nr, seed);
    let value = match bound {
        Some((a, v)) => {
            let d = (v - dot(&x)) * u[0].inverse().expect("u_0");
            x[0] += d;
            if bad {
                x[1] += PE::one();
            }
            a
        }
        None => dot(&x),
    };
    let claim = EvalClaim { point, value };
    let mut tp = t0();
    absorb_row_scales(&mut tp, &scale);
    let ms = vec![b(seed + 7)];
    let s = prove_b(&mut tp, value, &u, &[x.clone()], &ms, nr, 2, seed + 2000);
    let p = RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: PE::zero(),
        x_final: if clear { s.unit.finals[0] } else { PE::zero() },
        masked: Some(s.unit.clone()),
    };
    let out = mp::rowscale(&scale, None, nr, nc, &claim, &mut t0(), &p).map_err(|e| e.why)?;
    Ok((out, Info { true_sigma: s.true_sigma, ms }, mle(&x, &s.g)))
}

/// A masked mm unit (n_a_row 1, n_k 4, n_b_col 2): its 2 output claims and true finals.
fn unit_mm(clear: bool, seed: u64) -> Result<((EvalClaim<PE>, EvalClaim<PE>), Info, (PE, PE)), String> {
    let (na, nk, nb) = (1usize, 4usize, 2usize);
    let (f, g) = (table(nk, seed), table(nk, seed + 77));
    let value = f.iter().zip(&g).fold(PE::zero(), |a, (x, y)| a + *x * *y);
    let claim = EvalClaim { point: pts(na + nb, seed + 40), value };
    let ones = vec![PE::one(); 1 << nk];
    let ms = vec![b(seed + 11), b(seed + 12)];
    let s = prove_b(&mut t0(), value, &ones, &[f.clone(), g.clone()], &ms, nk, 2, seed + 3000);
    let p = MatmulReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        a_final: if clear { s.unit.finals[0] } else { PE::zero() },
        b_final: PE::zero(),
        mu_t: None,
        masked: Some(s.unit.clone()),
    };
    let out = mp::mm::mm(na, nk, nb, &claim, &mut t0(), &p).map_err(|e| e.why)?;
    Ok((out, Info { true_sigma: s.true_sigma, ms }, (mle(&f, &s.g), mle(&g, &s.g))))
}

fn bump(a: PE, on: bool) -> PE {
    if on { a + PE::one() } else { a }
}

/// rowscale -> batch (mlp_norm -> x2_batch, n1_norm -> x_batch): 1 edge, w = 1.
fn fam_rs_batch(tm: Tm) -> Result<Vec<Info>, String> {
    let (out, i0, v) = unit_rowscale(pts(5, 50), 2, None, tm == Tm::ClearSrc, false, 17)?;
    let a = bump(out.value, tm == Tm::ClaimA);
    let (_, i1, _) = unit_batch(&[], Some((out.point, a, v)), tm == Tm::ClearRecv, tm == Tm::RecvTable, 9)?;
    Ok(vec![i0, i1])
}

/// batch -> rowscale (normed_batch / normed_wide_join -> mlp_norm): 1 edge, w = 1.
fn fam_batch_rs(tm: Tm) -> Result<Vec<Info>, String> {
    let (out, i0, v) = unit_batch(&[pts(3, 30)], None, tm == Tm::ClearSrc, false, 21)?;
    let a = bump(out.value, tm == Tm::ClaimA);
    let (_, i1, _) = unit_rowscale(out.point, 1, Some((a, v)), tm == Tm::ClearRecv, tm == Tm::RecvTable, 33)?;
    Ok(vec![i0, i1])
}

/// mm -> batch (scores_mm.0 -> q_join at w = alpha, scores_mm.1 -> k_batch at w = 1).
fn fam_mm_batch(tm: Tm) -> Result<Vec<Info>, String> {
    let ((ca, cb), i0, (v0, v1)) = unit_mm(tm == Tm::ClearSrc, 5)?;
    let a0 = bump(ca.value, tm == Tm::ClaimA);
    let (_, i1, _) = unit_batch(&[pts(5, 61)], Some((ca.point, a0, v0)), tm == Tm::ClearRecv, tm == Tm::RecvTable, 41)?;
    let (_, i2, _) = unit_batch(&[], Some((cb.point, cb.value, v1)), false, false, 45)?;
    Ok(vec![i0, i1, i2])
}

/// av_mm -> v_batch: the listed edge is final 1; Swap feeds final 0 (consistent prover).
fn fam_av_v(tm: Tm) -> Result<Vec<Info>, String> {
    let ((ca, cb), i0, (v0, v1)) = unit_mm(tm == Tm::ClearSrc, 7)?;
    let bound = if tm == Tm::Swap { (ca.point, ca.value, v0) } else { (cb.point, cb.value, v1) };
    let (_, i1, _) = unit_batch(&[], Some(bound), false, false, 47)?;
    Ok(vec![i0, i1])
}

/// av_mm, scores_mm -> q_join: the list names scores_mm.0; Swap feeds av_mm.0.
fn fam_d1(tm: Tm) -> Result<Vec<Info>, String> {
    let ((a0, _), i0, (v0, _)) = unit_mm(false, 7)?;
    let ((s0, _), i1, (w0, _)) = unit_mm(false, 5)?;
    let bound = if tm == Tm::Swap { (a0.point, a0.value, v0) } else { (s0.point, s0.value, w0) };
    let (_, i2, _) = unit_batch(&[], Some(bound), false, false, 49)?;
    Ok(vec![i0, i1, i2])
}

type Spec = (Vec<&'static str>, Vec<mp::FormbEdge>);
thread_local! {
    static SPEC: std::cell::RefCell<Option<Spec>> = const { std::cell::RefCell::new(None) };
}
fn spec(sites: &[&'static str], edges: &[mp::FormbEdge]) {
    SPEC.with(|c| *c.borrow_mut() = Some((sites.to_vec(), edges.to_vec())));
}

type Fam = fn(Tm) -> Result<Vec<Info>, String>;

fn open(n_b: usize, byte: Option<u8>) {
    mp::take_closings();
    match byte {
        Some(x) => mp::set_statement_byte(x),
        None => mp::set_statement(true),
    }
    mp::B_PER_LAYER_TEST.with(|c| c.set(Some(n_b)));
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = SPEC.with(|s| s.borrow().clone()));
    crate::skel::v4port::set_layer(LAYER as usize);
}
fn shut() {
    mp::take_closings();
    mp::set_statement(false);
    mp::B_PER_LAYER_TEST.with(|c| c.set(None));
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = None);
    let _ = crate::skel::v4port::end();
}

/// Run the family under the layer; its closings and infos.
fn closings(fam: Fam, tm: Tm, byte: Option<u8>) -> Result<(Vec<mp::Closing>, Vec<Info>), String> {
    open(0, byte);
    let r = fam(tm).map(|i| (mp::take_layer_closings(LAYER), i));
    shut();
    r
}

struct Layer {
    cs: Vec<Commitment>,
    items: Vec<TieItem>,
    d: Vec<LinClaim>,
    /// (claim, term) of each edge term in `d`.
    edges: Vec<(usize, usize)>,
    bound: Vec<u64>,
}

/// The layer list of the closings: their sigma claims, then 1 scalar claim per free final.
fn layer_of(cl: &[mp::Closing]) -> Layer {
    let cc = mp::closing_claims(LN, cl).expect("closing claims");
    let bound: Vec<u64> = cc.bound.iter().map(|x| x.1).collect();
    let term = |t: &crate::fasr_next::msc::LinTerm<PE>| cv::verify::LinTerm {
        oracle: t.oracle,
        offset: t.offset,
        log_size: t.log_size,
        point: t.point.iter().map(|x| gf_of(*x)).collect(),
        coef: gf_of(t.coef),
    };
    let mut d: Vec<LinClaim> =
        cc.lin.iter().map(|(_, c)| LinClaim { terms: c.terms.iter().map(term).collect(), value: gf_of(c.value) }).collect();
    let mut edges = Vec::new();
    for (i, c) in d.iter().enumerate() {
        for (j, t) in c.terms.iter().enumerate() {
            if t.log_size == 2 && bound.contains(&t.offset) {
                edges.push((i, j));
            }
        }
    }
    let (one, x) = (PE::one(), PE::basis(1));
    let x2 = x * x;
    let (z1, z2) = (x * (one + x).inverse().unwrap(), x2 * (one + x2).inverse().unwrap());
    for f in &cc.finals {
        d.push(LinClaim {
            terms: vec![
                cv::verify::LinTerm { oracle: 1, offset: 7, log_size: 4, point: vec![gf_of(z1); 4], coef: gf_of(one) },
                cv::verify::LinTerm { oracle: 1, offset: f.cell, log_size: 2, point: vec![gf_of(z1), gf_of(z2)], coef: gf_of(f.kappa * tail()) },
            ],
            value: gf_of(f.value),
        });
    }
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for c in cl {
        for j in 0..c.point.len() as u64 {
            items.push(TieItem { kind: TieKind::Block, cell: round_frame_cell(LN, r_i, j) - slot_base(LN) });
        }
        r_i += c.point.len() as u64;
    }
    let cs = vec![Commitment { root: [1; 32], log_n: LN, log_m: 0, layer: LAYER, oracle: mp::ORACLE_LAYER_MAIN, mode: MODE_H1K3E }];
    Layer { cs, items, d, edges, bound }
}

/// Build the layer list from 1 run, edit it, re-run the family and bind with
/// `n_b` expected. Ok(edge terms in the list).
fn bind(fam: Fam, tm: Tm, n_b: usize, byte: Option<u8>, edit: impl FnOnce(&mut Layer)) -> Result<usize, String> {
    let (cl, _) = closings(fam, tm, byte)?;
    let mut l = layer_of(&cl);
    edit(&mut l);
    open(n_b, byte);
    let r = fam(tm).and_then(|_| bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why));
    shut();
    r.map(|_| l.edges.len())
}

/// The equation the C2' opening of the layer list proves for each closing:
/// sigma = S(g) + sum over edge terms of coef m_src / tail. Returns (all hold, edge terms read).
fn identity(cl: &[mp::Closing], infos: &[Info]) -> (bool, usize) {
    let cc = mp::closing_claims(LN, cl).expect("closing claims");
    let mut m_at = std::collections::BTreeMap::new();
    let mut q = 0u64;
    for i in infos {
        for m in &i.ms {
            m_at.insert(scal_group_cell(LN, q), *m);
            q += 1;
        }
    }
    let bound: Vec<u64> = cc.bound.iter().map(|x| x.1).collect();
    let inv_tail = tail().inverse().unwrap();
    let (mut ok, mut n) = (cl.len() == infos.len(), 0usize);
    for (k, (_, c)) in cc.lin.iter().enumerate() {
        let mut e = PE::zero();
        for t in c.terms.iter().filter(|t| t.log_size == 2 && bound.contains(&t.offset)) {
            e += t.coef * m_at[&t.offset] * inv_tail;
            n += 1;
        }
        ok &= cl[k].sigma == infos[k].true_sigma + e;
    }
    (ok, n)
}

/// The suite every family runs; `n` = its edges.
fn suite(fam: Fam, n: usize) {
    assert!(n > 0);
    // honest: bound at the family count, and the opening equation holds over n edge terms
    assert_eq!(bind(fam, Tm::Honest, n, None, |_| {}), Ok(n), "honest layer binds");
    let (cl, infos) = closings(fam, Tm::Honest, None).expect("honest run");
    assert_eq!(mp::bound_count(&cl), n, "bound finals");
    assert_eq!(identity(&cl, &infos), (true, n), "honest sigma = S(g) + edges");
    // control of the count: a wrong expected count is refused by name
    for want in [n + 1, mp::FORMB_B_PER_LAYER] {
        let e = bind(fam, Tm::Honest, want, None, |_| {}).expect_err("count");
        assert!(e.starts_with(mp::NAME_EDGE_COUNT), "{e}");
    }
    // 1 consumer mask term changed: coef doubled, moved, dropped
    let e = bind(fam, Tm::Honest, n, None, |l| {
        let (i, j) = l.edges[0];
        l.d[i].terms[j].coef = l.d[i].terms[j].coef + l.d[i].terms[j].coef;
    })
    .expect_err("coef");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "coef: {e}");
    let e = bind(fam, Tm::Honest, n, None, |l| {
        let (i, j) = l.edges[0];
        l.d[i].terms[j].offset += 4;
    })
    .expect_err("moved");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "moved: {e}");
    let e = bind(fam, Tm::Honest, n, None, |l| {
        let (i, j) = l.edges[0];
        l.d[i].terms.remove(j);
    })
    .expect_err("dropped");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "dropped: {e}");
    // a bound cell in a 2nd claim
    let e = bind(fam, Tm::Honest, n, None, |l| {
        let (i, j) = l.edges[0];
        let mut t = l.d[i].terms[j].clone();
        t.coef = gf_of(PE::one());
        let col = cv::verify::LinTerm { oracle: 1, offset: 7, log_size: 4, point: t.point.iter().chain(&t.point).copied().collect(), coef: gf_of(PE::one()) };
        l.d.push(LinClaim { terms: vec![col, t], value: gf_of(b(3)) });
    })
    .expect_err("twice");
    assert!(e.starts_with(mp::NAME_EDGE_TWICE), "twice: {e}");
    // the masked input a changed: the listed edge refuses it by name
    let e = bind(fam, Tm::ClaimA, n, None, |_| {}).expect_err("a moved");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "a moved: {e}");
    let (cl, infos) = closings(fam, Tm::ClaimA, None).expect("a moved run");
    assert!(!identity(&cl, &infos).0, "a moved: the opening equation fails too");
    // a dishonest receiver (true sum != sum w v): binds, the opening equation fails
    assert_eq!(bind(fam, Tm::RecvTable, n, None, |_| {}), Ok(n));
    let (cl, infos) = closings(fam, Tm::RecvTable, None).expect("bad table run");
    let (ok, k) = identity(&cl, &infos);
    assert!(!ok && k == n, "dishonest receiver: sigma != S(g) + edges over {k} terms");
    // a B final sent in clear (source or receiver) is refused by name
    for tm in [Tm::ClearSrc, Tm::ClearRecv] {
        assert_eq!(closings(fam, tm, None).err(), Some(name(MaskRefusal::ClearFinal)));
    }
    // the same proof at statement bytes 0x07 and 0x00 is refused by name
    for byte in [0x07u8, 0x00] {
        assert_eq!(bind(fam, Tm::Honest, n, Some(byte), |_| {}), Err(name(MaskRefusal::Unmasked)), "byte {byte:#x}");
    }
    #[cfg(feature = "stmt_dev")]
    assert_eq!(bind(fam, Tm::Honest, n, Some(zkml_verifier::fasr_next::STMT_DEV), |_| {}), Ok(n), "0xF4 accepts");
}

const MM_B: [mp::FormbEdge; 2] = [(0, 0, 1, 1), (0, 1, 2, 0)];

#[test]
fn formb_rowscale_to_batch_binds_and_refuses_forgeries() {
    spec(&["rowscale", "batch"], &[(0, 0, 1, 0)]);
    suite(fam_rs_batch, 1);
}

#[test]
fn formb_batch_to_rowscale_binds_and_refuses_forgeries() {
    spec(&["batch", "rowscale"], &[(0, 0, 1, 0)]);
    suite(fam_batch_rs, 1);
}

#[test]
fn formb_mm_to_batch_binds_two_edges_at_w_alpha_and_1() {
    spec(&["mm", "batch", "batch"], &MM_B);
    suite(fam_mm_batch, 2);
    // the q_join edge carries w = alpha: its coef differs from the k_batch edge's form
    let (cl, _) = closings(fam_mm_batch, Tm::Honest, None).expect("run");
    assert_eq!(cl[1].edges.len(), 1);
    assert_eq!(cl[2].edges.len(), 1);
    assert_ne!(cl[1].edges[0].2, PE::one(), "w = alpha^1 on the 2nd claim");
    assert_eq!(cl[2].edges[0].2, PE::one(), "w = 1 on the 1st claim");
    assert_eq!((cl[1].edges[0].0, cl[1].edges[0].1), (0, 0));
    assert_eq!((cl[2].edges[0].0, cl[2].edges[0].1), (0, 1));
}

/// T-E25-IN-5 arm (d): a class A mm final (av_mm.0) in place of the listed B final.
#[test]
fn formb_tuple_binding_refuses_the_av_mm0_swap() {
    spec(&["mm", "batch"], &[(0, 1, 1, 0)]);
    assert_eq!(bind(fam_av_v, Tm::Honest, 1, None, |_| {}), Ok(1), "honest av_mm.1 edge");
    let e = bind(fam_av_v, Tm::Swap, 1, None, |_| {}).expect_err("swap");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "swap: {e}");
    // control: the swapped proof is valid under a list that names final 0 (what value
    // match let through); only the tuple refuses it
    spec(&["mm", "batch"], &[(0, 0, 1, 0)]);
    assert_eq!(bind(fam_av_v, Tm::Swap, 1, None, |_| {}), Ok(1), "swap binds where listed");
    let e = bind(fam_av_v, Tm::Honest, 1, None, |_| {}).expect_err("honest off-list");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "{e}");
}

/// T-E25-IN-5 arm (d1): q_join.0 fed av_mm.0 (scores_mm.0 a different value).
#[test]
fn formb_d1_av_mm0_into_q_join_refused_by_its_tuple() {
    const SITES: [&str; 3] = ["mm", "mm", "batch"];
    spec(&SITES, &[(1, 0, 2, 0)]);
    let (cl, _) = closings(fam_d1, Tm::Honest, None).expect("run");
    assert_ne!(cl[0].finals[0], cl[1].finals[0], "av_mm.0 != scores_mm.0");
    assert_eq!((cl[0].bound[0], cl[1].bound[0], cl[2].edges.len()), (false, true, 1));
    assert_eq!(bind(fam_d1, Tm::Honest, 1, None, |_| {}), Ok(1), "honest scores_mm.0 edge");
    let e = bind(fam_d1, Tm::Swap, 1, None, |_| {}).expect_err("d1 plant");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "d1: {e}");
    // control: the plant is a valid proof under a list naming av_mm.0
    spec(&SITES, &[(0, 0, 2, 0)]);
    assert_eq!(bind(fam_d1, Tm::Swap, 1, None, |_| {}), Ok(1), "plant binds where listed");
}

/// Y1: NAME_EDGE_SITE and NAME_EDGE_UNBOUND in the verifier, each with its control.
#[test]
fn formb_site_and_unbound_refused_by_name() {
    spec(&["mm", "batch", "batch"], &MM_B);
    assert_eq!(bind(fam_mm_batch, Tm::Honest, 2, None, |_| {}), Ok(2), "control");
    spec(&["mm", "batch", "rowscale"], &MM_B);
    let e = bind(fam_mm_batch, Tm::Honest, 2, None, |_| {}).expect_err("site");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "site: {e}");
    spec(&["mm", "batch", "batch", "batch"], &MM_B);
    let e = bind(fam_mm_batch, Tm::Honest, 2, None, |_| {}).expect_err("place count");
    assert!(e.starts_with(mp::NAME_EDGE_SITE), "place count: {e}");
    spec(&["mm", "batch", "batch"], &[(0, 0, 1, 1), (0, 1, 2, 3)]);
    let e = bind(fam_mm_batch, Tm::Honest, 2, None, |_| {}).expect_err("unbound");
    assert!(e.starts_with(mp::NAME_EDGE_UNBOUND), "unbound: {e}");
}

/// The public list of a full layer: 291 edges (the literal is its cross-check), each
/// source final and each receiver port once, sources before receivers, kinds closed.
#[test]
fn formb_public_edge_list_is_closed_and_counts_291() {
    let units = mp::port_units();
    let list = mp::formb_edge_list_full();
    assert_eq!((units.len(), list.len()), (256, mp::FORMB_B_PER_LAYER));
    let mut by_kind = std::collections::BTreeMap::new();
    let (mut src, mut dst) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    for &(s, a, d, p) in &list {
        assert!(s < d && src.insert((s, a)) && dst.insert((d, p)), "{s}.{a} -> {d}.{p}");
        *by_kind.entry((units[s], a, units[d])).or_insert(0usize) += 1;
    }
    let want = [
        (("av_mm", 1, "v_batch"), 32),
        (("mlp_norm", 0, "x2_batch"), 1),
        (("n1_norm", 0, "x_batch"), 1),
        (("normed_wide_join", 0, "mlp_norm"), 1),
        (("scores_mm", 0, "q_join"), 128),
        (("scores_mm", 1, "k_batch"), 128),
    ];
    assert_eq!(by_kind.into_iter().collect::<Vec<_>>(), want.to_vec());
}
