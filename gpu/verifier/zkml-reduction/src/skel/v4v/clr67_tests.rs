//! CLR67 composed tests of the C1a fold (M-X91): a clear class A final vf rides
//! its wire field; its scalar term w kappa tail on its own home cell joins the
//! unit's sigma claim and the value gains w (fa - vf). The arms run under a
//! layer, `bind_port_closings` (the 1-layer verifier's caller) binds the list,
//! and `identity` models the C2' opening: value = S(g) + sum coef m / tail.
//! The toy masked prover is written from the text (finals f(g) + m g_t (1 - g_t)).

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
use crate::resident::reduce::{eq_weights_ext, lift, BatchClaimsProof, HadamardReduceProof, MatmulReduceProof};
use crate::skel::mask_slot::{round_frame_cell, scal_group_cell, slot_base};
use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};
use ark_ff::{Field, One, Zero};

const LN: u32 = 22;
const LAYER: u32 = 6;
const BATCH_SITES: [&str; 7] = ["q_join", "k_batch", "v_batch", "n1_batch", "normed_batch", "x2_batch", "x_batch"];

fn b(x: u64) -> PE {
    lift(Goldilocks::from(x))
}
fn mle(tab: &[PE], p: &[PE]) -> PE {
    tab.iter().enumerate().fold(PE::zero(), |acc, (x, v)| {
        acc + *v * p.iter().enumerate().fold(PE::one(), |w, (i, pi)| w * if (x >> i) & 1 == 1 { *pi } else { PE::one() - *pi })
    })
}
fn horner(c: &[PE], x: PE) -> PE {
    c.iter().rev().fold(PE::zero(), |a, ci| a * x + *ci)
}
fn cube(x: usize, m: usize) -> Vec<PE> {
    (0..m).map(|i| b(((x >> i) & 1) as u64)).collect()
}
fn tab(k: usize, seed: u64) -> Vec<PE> {
    (0..1usize << k).map(|i| b(seed + 11 * (i * i) as u64 + 3 * i as u64 + 1)).collect()
}
fn pts(n: usize, seed: u64) -> Vec<PE> {
    (0..n).map(|i| b(seed + 5 * i as u64 + 2)).collect()
}
fn tr() -> Transcript {
    Transcript::new(b"clr67-fold")
}
fn gf(v: PE) -> crate::fasr_next::c2p_verify::gf::E {
    crate::fasr_next::c2p_verify::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[v])).expect("GF(p^3) bytes")
}
fn tail() -> PE {
    let x = PE::basis(1);
    (PE::one() + x) * (PE::one() + x * x)
}
fn refusal(r: MaskRefusal) -> String {
    r.name().to_string()
}

/// Per unit, in run order: the toy prover's S(g) and the masks of its finals.
struct Info {
    s_g: PE,
    ms: Vec<PE>,
    /// eps-free masked summand W(g) prod (f_a(g) + m_a t_a (1 - t_a)) at the final point.
    f_g: PE,
}

/// Masked prover of sum_x W(x) prod_a (f_a(x) + m_a x_t (1 - x_t)), t = k - 1 - a.
/// Returns (unit, S(g), g, true f_a(g)).
#[allow(clippy::too_many_arguments)]
fn prove_m(t: &mut Transcript, w: &[PE], fs: &[Vec<PE>], ms: &[PE], k: usize, d: usize, seed: u64) -> (MaskedPort, PE, Vec<PE>, Vec<PE>, PE) {
    let ts: Vec<usize> = (0..fs.len()).map(|a| k - 1 - a).collect();
    let degs: Vec<usize> = (0..k).map(|j| if ts.contains(&j) { d + 1 } else { d }).collect();
    let s: Vec<Vec<PE>> = degs.iter().enumerate().map(|(j, &dj)| (0..=dj).map(|e| b(seed + 17 * (j * 8 + e) as u64)).collect()).collect();
    let s_at = |p: &[PE]| p.iter().zip(&s).fold(PE::zero(), |a, (x, c)| a + horner(c, *x));
    let f_at = |p: &[PE]| {
        fs.iter().zip(ms).zip(&ts).fold(mle(w, p), |acc, ((f, m), &tt)| acc * (mle(f, p) + *m * p[tt] * (PE::one() - p[tt])))
    };
    let mu_t = (0..1usize << k).fold(PE::zero(), |a, x| a + s_at(&cube(x, k)));
    let mut view = TView::new(t);
    absorb_ext(&mut view, MSC_MU_T, &[mu_t]);
    let eps = PE::challenge(&mut view, MSC_EPS);
    let (mut g, mut rounds) = (Vec::<PE>::new(), Vec::new());
    for (j, &dj) in degs.iter().enumerate() {
        let h = |xv: PE| {
            (0..1usize << (k - j - 1)).fold(PE::zero(), |a, y| {
                let mut p = g.clone();
                p.push(xv);
                p.extend(cube(y, k - j - 1));
                a + eps * f_at(&p) + s_at(&p)
            })
        };
        let mut msg = vec![h(b(0))];
        msg.extend((2..=dj).map(|n| h(b(n as u64))));
        absorb_ext(&mut view, SC_ROUND, &msg);
        g.push(PE::challenge(&mut view, SC_CH));
        rounds.push(msg);
    }
    let truth: Vec<PE> = fs.iter().map(|f| mle(f, &g)).collect();
    let finals = truth.iter().zip(ms).zip(&ts).map(|((v, m), &tt)| *v + *m * g[tt] * (PE::one() - g[tt])).collect();
    (MaskedPort { mu_t, rounds, finals }, s_at(&g), g.clone(), truth, f_at(&g))
}

/// A masked batch unit at `site`; `clear` sends vf + `delta` in f_final. Returns (out value, info, vf).
fn unit_batch(site: &str, clear: Option<PE>, seed: u64) -> Result<(PE, Info, PE), String> {
    let n = 3;
    let f = tab(n, seed);
    let claims: Vec<EvalClaim<PE>> =
        [30u64, 60].iter().map(|&s| pts(n, seed + s)).map(|p| EvalClaim { value: mle(&f, &p), point: p }).collect();
    let mut tp = tr();
    crate::stark::attn::ext::absorb_eval_claims(&mut tp, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(&mut tp);
    let (mut w, mut pw) = (vec![PE::zero(); 1 << n], PE::one());
    for c in &claims {
        for (i, e) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *e;
        }
        pw *= alpha;
    }
    let ms = vec![b(seed + 9)];
    let (unit, s_g, _, truth, f_g) = prove_m(&mut tp, &w, &[f], &ms, n, 2, seed + 500);
    let p = BatchClaimsProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        f_final: clear.map_or(PE::zero(), |d| truth[0] + d),
        masked: Some(unit),
    };
    let out = mp::batch_at(site, n, &claims, &mut tr(), &p).map_err(|e| e.why)?;
    Ok((out.value, Info { s_g, ms, f_g }, truth[0]))
}

/// A masked hadamard unit at `site` (2 finals); final i clear as vf + `clear[i]`.
/// Returns (out values, info, true finals).
fn unit_hadamard2(site: &str, clear: [Option<PE>; 2], seed: u64) -> Result<([PE; 2], Info, Vec<PE>), String> {
    let n = 3;
    let (a, bb) = (tab(n, seed), tab(n, seed + 40));
    let point = pts(n, seed + 20);
    let w = eq_weights_ext(&point);
    let value = (0..a.len()).fold(PE::zero(), |s, i| s + w[i] * a[i] * bb[i]);
    let ms = vec![b(seed + 7), b(seed + 8)];
    let (unit, s_g, _, truth, f_g) = prove_m(&mut tr(), &w, &[a, bb], &ms, n, 3, seed + 700);
    let p = HadamardReduceProof {
        sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
        a_final: clear[0].map_or(PE::zero(), |d| truth[0] + d),
        b_final: clear[1].map_or(PE::zero(), |d| truth[1] + d),
        masked: Some(unit),
    };
    let (ca, cb) = mp::hadamard_at(site, n, &EvalClaim { point, value }, &mut tr(), &p).map_err(|e| e.why)?;
    Ok(([ca.value, cb.value], Info { s_g, ms, f_g }, truth))
}

/// A masked hadamard unit at `site`; final 0 clear as vf + `delta`.
fn unit_hadamard(site: &str, clear: Option<PE>, seed: u64) -> Result<(PE, Info, PE), String> {
    let (out, info, truth) = unit_hadamard2(site, [clear, None], seed)?;
    Ok((out[0], info, truth[0]))
}

/// A masked rope unit at `site` (class C, [D22] scratch); x_final = vf + `delta`.
fn unit_rope(site: &str, clear: Option<PE>, seed: u64) -> Result<(PE, Info, PE), String> {
    let n = 4;
    let base = |s: u64| (0..1usize << n).map(|i| Goldilocks::from(s + 13 * (i * i) as u64 + 5 * i as u64 + 1)).collect::<Vec<_>>();
    let (c, s) = (base(seed), base(seed + 70));
    let x = tab(n, seed + 30);
    let point = pts(n, seed + 20);
    let w = crate::stark::attn::ext::gen_rope_weights(&point, &c, &s);
    let value = w.iter().zip(&x).fold(PE::zero(), |a, (wi, xi)| a + *wi * *xi);
    let ms = vec![b(seed + 6)];
    let (unit, s_g, _, truth, f_g) = prove_m(&mut tr(), &w, &[x], &ms, n, 2, seed + 800);
    let p = crate::stark::attn::ext::GenRopeProofExt {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        x_final: clear.map_or(PE::zero(), |d| truth[0] + d),
        masked: Some(unit),
    };
    let out = mp::rope::rope_at(site, n, &c, &s, &EvalClaim { point, value }, &mut tr(), &p).map_err(|e| e.why)?;
    Ok((out.value, Info { s_g, ms, f_g }, truth[0]))
}

/// A masked mm unit at `site` (n_a_row 1, n_k 4, n_b_col 2); a_final = vf + `delta`, b_final `b1`.
fn unit_mm(site: &str, clear: Option<PE>, b1: PE, seed: u64) -> Result<(PE, Info, PE), String> {
    let (na, nk, nb) = (1usize, 4usize, 2usize);
    let (f, g) = (tab(nk, seed), tab(nk, seed + 50));
    let value = f.iter().zip(&g).fold(PE::zero(), |a, (x, y)| a + *x * *y);
    let ms = vec![b(seed + 3), b(seed + 4)];
    let (unit, s_g, _, truth, f_g) = prove_m(&mut tr(), &vec![PE::one(); 1 << nk], &[f, g], &ms, nk, 2, seed + 900);
    let p = MatmulReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        a_final: clear.map_or(PE::zero(), |d| truth[0] + d),
        b_final: b1,
        mu_t: None,
        masked: Some(unit),
    };
    let (ca, _) = mp::mm::mm_at(site, na, nk, nb, &EvalClaim { point: pts(na + nb, seed + 60), value }, &mut tr(), &p)
        .map_err(|e| e.why)?;
    Ok((ca.value, Info { s_g, ms, f_g }, truth[0]))
}

/// 1 clear class A unit (the row) and 1 free unsited batch (its final keeps Z-L7).
#[derive(Clone, Copy)]
enum Row {
    Batch(&'static str),
    Swiglu,
    AvMm,
    /// class C: q_rope or k_rope, final 0 clear
    Rope(&'static str),
    /// class C: swiglu with final 0 (A) and final 1 (C) clear; delta on final 1
    SwigluC,
}

fn run_row(row: Row, delta: PE) -> Result<Vec<Info>, String> {
    let (out, i0, vf) = match row {
        Row::Batch(s) => unit_batch(s, Some(delta), 101)?,
        Row::Swiglu => {
            // swiglu.1 is class C: listed, so it is sent clear (honest) beside final 0
            let (out, i, truth) = unit_hadamard2("swiglu", [Some(delta), Some(PE::zero())], 202)?;
            if out[1] != truth[1] {
                return Err("consumer claim is not the sent vf (final 1)".into());
            }
            (out[0], i, truth[0])
        }
        Row::AvMm => unit_mm("av_mm", Some(delta), PE::zero(), 303)?,
        Row::Rope(s) => unit_rope(s, Some(delta), 111)?,
        Row::SwigluC => {
            let (out, i, truth) = unit_hadamard2("swiglu", [Some(PE::zero()), Some(delta)], 212)?;
            if out[0] != truth[0] {
                return Err("consumer claim is not the sent vf (final 0)".into());
            }
            (out[1], i, truth[1])
        }
    };
    // the consumer reads the sent vf
    if out != vf + delta {
        return Err("consumer claim is not the sent vf".into());
    }
    let (_, i1, _) = unit_batch("batch", None, 404)?;
    Ok(vec![i0, i1])
}

/// The public units (VF_AT_C1A names) and form (b) sites of a row's toy layer.
fn pub_of(row: Option<Row>) -> (Vec<&'static str>, Vec<&'static str>) {
    match row {
        Some(Row::Batch(s)) => (vec![s, "free"], vec!["batch", "batch"]),
        Some(Row::Swiglu) => (vec!["swiglu", "free"], vec!["hadamard", "batch"]),
        Some(Row::AvMm) => (vec!["av_mm", "free"], vec!["mm", "batch"]),
        Some(Row::Rope(s)) => (vec![s, "free"], vec!["rope", "batch"]),
        Some(Row::SwigluC) => (vec!["swiglu", "free"], vec!["hadamard", "batch"]),
        None => (vec!["free"], vec!["batch"]),
    }
}

fn open(n_vf: usize, byte: Option<u8>, row: Option<Row>) {
    open_as(n_vf, byte, pub_of(row));
}
fn open_as(n_vf: usize, byte: Option<u8>, (units, sites): (Vec<&'static str>, Vec<&'static str>)) {
    mp::take_closings();
    match byte {
        Some(x) => mp::set_statement_byte(x),
        None => mp::set_statement(true),
    }
    mp::B_PER_LAYER_TEST.with(|c| c.set(Some(0)));
    mp::VF_PER_LAYER_TEST.with(|c| c.set(Some(n_vf)));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = Some(units));
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = Some((sites, vec![])));
    crate::skel::v4port::set_layer(LAYER as usize);
}
fn shut() {
    mp::take_closings();
    mp::set_statement(false);
    mp::B_PER_LAYER_TEST.with(|c| c.set(None));
    mp::VF_PER_LAYER_TEST.with(|c| c.set(None));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = None);
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = None);
    mp::FOLD_W_ONE.with(|c| c.set(false));
    let _ = crate::skel::v4port::end();
}

/// The clear finals of a row's toy layer.
fn n_clear(row: Row) -> usize {
    if matches!(row, Row::Swiglu | Row::SwigluC) {
        2
    } else {
        1
    }
}

fn closings(row: Row, delta: PE, byte: Option<u8>) -> Result<(Vec<mp::Closing>, Vec<Info>), String> {
    open(n_clear(row), byte, Some(row));
    let r = run_row(row, delta).map(|i| (mp::take_layer_closings(LAYER), i));
    shut();
    r
}

struct Layer {
    cs: Vec<Commitment>,
    items: Vec<TieItem>,
    d: Vec<LinClaim>,
    /// (claim, term) of each folded scalar term in `d`.
    folded: Vec<(usize, usize)>,
}

/// The layer list of the closings: their sigma claims, then 1 Z-L7 claim per free final.
fn layer_of(cl: &[mp::Closing]) -> Layer {
    let cc = mp::closing_claims(LN, cl).expect("closing claims");
    let cells: Vec<u64> = cc.folded.iter().map(|x| x.1).collect();
    let term = |t: &crate::fasr_next::msc::LinTerm<PE>| cv::verify::LinTerm {
        oracle: t.oracle,
        offset: t.offset,
        log_size: t.log_size,
        point: t.point.iter().map(|x| gf(*x)).collect(),
        coef: gf(t.coef),
    };
    let mut d: Vec<LinClaim> = cc.lin.iter().map(|(_, c)| LinClaim { terms: c.terms.iter().map(term).collect(), value: gf(c.value) }).collect();
    let mut folded = Vec::new();
    for (i, c) in d.iter().enumerate() {
        for (j, t) in c.terms.iter().enumerate() {
            if t.log_size == 2 && cells.contains(&t.offset) {
                folded.push((i, j));
            }
        }
    }
    let (one, x) = (PE::one(), PE::basis(1));
    let x2 = x * x;
    let (z1, z2) = (x * (one + x).inverse().unwrap(), x2 * (one + x2).inverse().unwrap());
    for f in &cc.finals {
        d.push(LinClaim {
            terms: vec![
                cv::verify::LinTerm { oracle: 1, offset: 7, log_size: 4, point: vec![gf(z1); 4], coef: gf(one) },
                cv::verify::LinTerm { oracle: 1, offset: f.cell, log_size: 2, point: vec![gf(z1), gf(z2)], coef: gf(f.kappa * tail()) },
            ],
            value: gf(f.value),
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
    Layer { cs, items, d, folded }
}

/// Build the list from 1 run, edit it, re-run the row with `n_vf` expected and bind.
/// Ok(folded terms in the list).
fn bind(row: Row, delta: PE, n_vf: usize, byte: Option<u8>, edit: impl FnOnce(&mut Layer)) -> Result<usize, String> {
    let (cl, _) = closings(row, delta, byte)?;
    let mut l = layer_of(&cl);
    edit(&mut l);
    open(n_vf, byte, Some(row));
    let r = run_row(row, delta).and_then(|_| bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why));
    shut();
    r.map(|_| l.folded.len())
}

/// The equation the C2' opening proves per closing: value = S(g) + sum over the
/// folded and bound scalar terms of coef m / tail. Returns (all hold, terms read).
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
    let cells: Vec<u64> = cc.folded.iter().chain(&cc.bound).map(|x| x.1).collect();
    let inv_tail = tail().inverse().unwrap();
    let (mut ok, mut n) = (cc.lin.len() == infos.len(), 0usize);
    for (k, (_, c)) in cc.lin.iter().enumerate() {
        let mut e = PE::zero();
        for t in c.terms.iter().filter(|t| t.log_size == 2 && cells.contains(&t.offset)) {
            e += t.coef * m_at[&t.offset] * inv_tail;
            n += 1;
        }
        ok &= c.value == infos[k].s_g + e;
    }
    (ok, n)
}

fn rows() -> Vec<(Row, PE)> {
    let mut r: Vec<(Row, PE)> = BATCH_SITES.iter().map(|&s| (Row::Batch(s), b(1))).collect();
    r.push((Row::Swiglu, b(1)));
    r.push((Row::AvMm, b(1)));
    // 10th row: av_mm with a delta off the base field
    r.push((Row::AvMm, PE::basis(1) + b(3)));
    r
}

/// `bind_port_closings` as it was at 7035e063 (the oracle of the old-against-new test below): the same
/// text, with the first forms of `closing_claims` and `bind_layer_lin` (`mp::first_forms`, test builds only).
fn old_bind_port_closings(l: u32, cs: &[Commitment], d: &[LinClaim], items: &[crate::fasr_next::msc::TieItem]) -> Result<(), Refused> {
    use crate::fasr_next::msc::TieKind;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START};
    let cl = mp::take_layer_closings(l);
    if cl.is_empty() {
        return Ok(());
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Err(st(format!("{}: layer {l} has no oracle 1", mp::NAME_CLOSING_UNBOUND)));
    };
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let (lo, hi) = (base + R_B_START, base + R_B_START + R_B_CELLS);
    let have: Vec<(Vec<u8>, bool)> = d
        .iter()
        .map(|c| {
            let rb = !c.terms.is_empty() && c.terms.iter().all(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset >= lo && t.offset < hi);
            (c.bytes(), rb)
        })
        .collect();
    let blocks: Vec<u64> = items.iter().filter(|i| matches!(i.kind, TieKind::Block | TieKind::Block32)).map(|i| i.cell).collect();
    mp::first_forms::bind_layer_lin(main.log_n, &cl, &have, &blocks).map_err(st)?;
    // part B: the Z-L7 scalar claim of every final is in the layer list
    let cc = mp::first_forms::closing_claims(main.log_n, &cl).map_err(st)?;
    // form (b): the public edge list binds by tuple, every listed edge, at its count
    mp::formb_layer_check(&cl).map_err(|e| st(format!("{e} (layer {l})")))?;
    // C1a class A: at 0xF4 the closed list of clear finals, folded into their own sigma
    if mp::statement() {
        mp::vf_check(&cl).map_err(st)?;
    } else if !cc.folded.is_empty() {
        return Err(st(format!("{}: layer {l} has {}", mp::NAME_VF_BYTE, cc.folded.len())));
    }
    bind_final_scalar_claims(&cc, main.log_n, d).map(|_| ()).map_err(st)
}

fn rname(r: Row) -> String {
    match r {
        Row::Batch(s) | Row::Rope(s) => s.to_string(),
        Row::Swiglu => "swiglu".into(),
        Row::AvMm => "av_mm".into(),
        Row::SwigluC => "swiglu_c".into(),
    }
}

/// Plant `cl` as the layer's closings, then bind `l` with the old caller, the new wrapper (no memo)
/// or the new caller with `memo` (what `finish()` keeps from `part_f_layer_lin_with_claims`).
fn bind_planted(old: bool, row: Row, byte_on: bool, n_vf: usize, cl: &[mp::Closing], l: &Layer, memo: Option<mp::ClosingMemo>) -> Result<(), Refused> {
    open(n_vf, None, Some(row));
    if !byte_on {
        mp::set_statement(false);
    }
    mp::first_forms::plant_closings(cl.to_vec());
    let r = if old {
        old_bind_port_closings(LAYER, &l.cs, &l.d, &l.items)
    } else if memo.is_some() {
        bind_port_closings_with(LAYER, &l.cs, &l.d, &l.items, memo)
    } else {
        bind_port_closings(LAYER, &l.cs, &l.d, &l.items)
    };
    shut();
    r
}

/// The 1-layer verifier's caller, new against old, on the closings of real masked units and on planted
/// tampers of their list, items, closings and statement byte: the verdict is the same value, the
/// same refusal site and the same refusal text in every case (private rows at 0xF4; the byte off is
/// the open case: no closing is kept and the layer binds with nothing to check, or the byte is refused).
#[test]
fn old_and_new_bind_port_closings_give_the_same_site_and_text_on_tampers() {
    use std::collections::BTreeSet;
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let (mut n, mut oks, mut differ) = (0usize, 0usize, 0usize);
    let (mut memo_own, mut memo_stale, mut stale_other) = (0usize, 0usize, 0usize);
    for row in [Row::Batch("q_join"), Row::Batch("x_batch"), Row::Swiglu, Row::AvMm, Row::Rope("q_rope")] {
        let Ok((cl, _)) = closings(row, PE::zero(), None) else { continue };
        let k = n_clear(row);
        type Edit = Box<dyn Fn(&mut Layer)>;
        type CEdit = Box<dyn Fn(&mut Vec<mp::Closing>)>;
        let layer_edits: Vec<(&str, Edit)> = vec![
            ("honest", Box::new(|_| {})),
            ("claim dropped", Box::new(|l| { l.d.remove(0); })),
            ("last claim dropped", Box::new(|l| { l.d.pop(); })),
            ("value + 1", Box::new(|l| { l.d[0].value = l.d[0].value + gf(b(1)); })),
            ("claim twice", Box::new(|l| { let c = l.d[0].clone(); l.d.push(c); })),
            ("terms reversed", Box::new(|l| l.d.iter_mut().for_each(|c| c.terms.reverse()))),
            ("claims reversed", Box::new(|l| l.d.reverse())),
            ("first term cut", Box::new(|l| { l.d[0].terms.remove(0); })),
            ("last claim cut to 1 term", Box::new(|l| { let c = l.d.last_mut().unwrap(); c.terms.truncate(1); })),
            ("last claim without its first term", Box::new(|l| { l.d.last_mut().unwrap().terms.remove(0); })),
            ("last claim value + 1", Box::new(|l| { let c = l.d.last_mut().unwrap(); c.value = c.value + gf(b(1)); })),
            ("item dropped", Box::new(|l| { l.items.remove(0); })),
            ("item twice", Box::new(|l| { let it = TieItem { kind: TieKind::Block, cell: l.items[0].cell }; l.items.push(it); })),
            ("no items", Box::new(|l| l.items.clear())),
            ("no oracle 1", Box::new(|l| l.cs.clear())),
            ("log_n 3", Box::new(|l| l.cs[0].log_n = 3)),
            ("folded term dropped", Box::new(|l| { if let Some(&(i, j)) = l.folded.first() { l.d[i].terms.remove(j); } })),
        ];
        let closing_edits: Vec<(&str, CEdit)> = vec![
            ("closings kept", Box::new(|_| {})),
            ("kappas pop", Box::new(|c| { c[0].kappas.pop(); })),
            ("finals pop", Box::new(|c| { c[0].finals.pop(); })),
            ("point pop", Box::new(|c| { c[0].point.pop(); })),
            ("degs cleared", Box::new(|c| c[0].degs.clear())),
            ("sigma + 1", Box::new(|c| c[0].sigma = c[0].sigma + PE::one())),
            ("clear and bound", Box::new(|c| { c[0].bound[0] = true; })),
            ("clear dropped", Box::new(|c| c[0].clear[0] = None)),
            ("edge out of range", Box::new(|c| c[0].edges.push((9, 0, PE::one())))),
            ("closings in another layer", Box::new(|c| c.iter_mut().for_each(|x| x.layer = Some(LAYER + 1)))),
            ("closings with no layer", Box::new(|c| c.iter_mut().for_each(|x| x.layer = None))),
            ("closing twice", Box::new(|c| { let x = c[0].clone(); c.push(x); })),
            ("last closing dropped", Box::new(|c| { c.pop(); })),
            ("first closing dropped", Box::new(|c| { c.remove(0); })),
        ];
        let mut cases: Vec<(String, Vec<mp::Closing>, Layer, bool, usize)> = Vec::new();
        for (name, e) in &layer_edits {
            let mut l = layer_of(&cl);
            e(&mut l);
            cases.push((format!("{}: {name}", rname(row)), cl.clone(), l, true, k));
        }
        for (name, e) in &closing_edits {
            let mut c = cl.clone();
            e(&mut c);
            cases.push((format!("{}: {name}", rname(row)), c, layer_of(&cl), true, k));
        }
        for (name, byte_on, nv) in [("byte off", false, k), ("1 clear too many", true, k + 1), ("no clear final expected", true, 0)] {
            cases.push((format!("{}: {name}", rname(row)), cl.clone(), layer_of(&cl), byte_on, nv));
        }
        for (what, c, l, on, nv) in cases {
            let new = bind_planted(false, row, on, nv, &c, &l, None);
            let old = bind_planted(true, row, on, nv, &c, &l, None);
            assert_eq!(new, old, "{what}");
            n += 1;
            // the memo `finish()` would hold (made from these closings), and a stale one (made
            // from the honest closings of the row while these are planted): both give the old verdict
            let n_main = l.cs.iter().find(|x| x.oracle == mp::ORACLE_LAYER_MAIN).map_or(LN, |x| x.log_n);
            let memo_of = |cs: &[mp::Closing]| mp::closing_claims(n_main, cs).ok().map(|cc| (n_main, cs.to_vec(), cc));
            if let Some(m) = memo_of(&c) {
                assert_eq!(bind_planted(false, row, on, nv, &c, &l, Some(m)), old, "{what}: memo of the planted closings");
                memo_own += 1;
            }
            if let Some(m) = memo_of(&cl) {
                let other = m.1 != c;
                assert_eq!(bind_planted(false, row, on, nv, &c, &l, Some(m)), old, "{what}: stale memo");
                memo_stale += 1;
                stale_other += usize::from(other);
            }
            match &new {
                Ok(()) => oks += 1,
                Err(e) => {
                    seen.insert(e.why.split(':').next().unwrap_or("").to_string());
                    differ += 1;
                }
            }
        }
    }
    eprintln!("BINDOLD n {n} ok {oks} refused {differ} memo_own {memo_own} memo_stale {memo_stale} stale_other {stale_other} names {seen:?}");
    assert!(n >= 150 && oks >= 20 && differ >= 60, "n {n} ok {oks} refused {differ}");
    assert!(memo_own >= 100 && memo_stale >= 100 && stale_other >= 40, "memo arms: own {memo_own} stale {memo_stale} of other closings {stale_other}");
    let names = [
        mp::NAME_CLOSING_DROPPED, mp::NAME_CLOSING_ITEM, mp::NAME_VF_COUNT, mp::NAME_VF_BYTE, mp::NAME_VF_BOUND, mp::NAME_CLOSING_SHAPE,
        mp::NAME_FINAL_NO_CONSUMER, mp::NAME_CLOSING_UNBOUND, mp::NAME_SLOT_SHAPE, mp::NAME_FINAL_MISMATCH, mp::NAME_CLOSING_EXTRA,
    ];
    for name in names {
        assert!(seen.iter().any(|e| e.starts_with(name)), "refusal {name} not seen in {seen:?}");
    }
}

#[test]
fn c1a_fold_binds_each_class_a_kind_and_a_tampered_vf_fails_the_opening() {
    let mut n_rows = 0usize;
    for (row, delta) in rows() {
        // honest: binds with 1 folded term, the opening equation holds
        let n = n_clear(row);
        assert_eq!(bind(row, PE::zero(), n, None, |_| {}), Ok(n), "honest binds");
        let (cl, infos) = closings(row, PE::zero(), None).expect("honest run");
        assert_eq!(cl[0].clear.iter().filter(|x| x.is_some()).count(), n);
        assert!(!cl[0].fold.is_zero(), "fold drawn after vf");
        assert_eq!(identity(&cl, &infos), (true, n), "honest value = S(g) + w kappa m");
        // tampered vf: the list binds (no new claim), the opening equation fails
        assert_eq!(bind(row, delta, n, None, |_| {}), Ok(n), "tampered binds");
        let (cl, infos) = closings(row, delta, None).expect("tampered run");
        let (ok, k) = identity(&cl, &infos);
        assert!(!ok && k == n, "tampered vf: value != S(g) + w kappa m over {k} terms");
        n_rows += 1;
    }
    assert_eq!(n_rows, 10, "9 kinds + av_mm off the base field");
}

#[test]
fn c1a_fold_count_is_closed_by_name_with_a_control() {
    let row = Row::Batch("q_join");
    assert_eq!(bind(row, PE::zero(), 1, None, |_| {}), Ok(1), "control: count 1 binds");
    for want in [2usize, mp::VF_PER_LAYER] {
        let e = bind(row, PE::zero(), want, None, |_| {}).expect_err("count");
        assert!(e.starts_with(mp::NAME_VF_COUNT), "{want}: {e}");
    }
    // a folded term dropped from its sigma claim: the claim is no longer the closing's
    let e = bind(row, PE::zero(), 1, None, |l| {
        let (i, j) = l.folded[0];
        l.d[i].terms.remove(j);
    })
    .expect_err("dropped");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "dropped: {e}");
}

#[test]
fn c1a_fold_shift_between_two_finals_needs_distinct_weights() {
    // an unsited hadamard (2 finals) with both finals marked clear by hand
    open(1, None, None);
    let (_, info, _) = unit_hadamard("hadamard", None, 505).expect("run");
    let base = mp::take_layer_closings(LAYER);
    shut();
    assert_eq!(base.len(), 1);
    let vf: Vec<PE> = (0..2).map(|i| base[0].finals[i] - base[0].kappas[i] * info.ms[i]).collect();
    let alpha = b(77) + PE::basis(1);
    let shifted = |d: PE| {
        let mut c = base.clone();
        c[0].clear = vec![Some(vf[0] + d), Some(vf[1] - d)];
        c[0].fold = alpha;
        c
    };
    let infos = || vec![Info { s_g: info.s_g, ms: info.ms.clone(), f_g: info.f_g }];
    assert_eq!(identity(&shifted(PE::zero()), &infos()), (true, 2), "control: honest pair holds");
    assert_eq!(identity(&shifted(b(5)), &infos()), (false, 2), "SHIFT refused under w = alpha^(i+1)");
    mp::FOLD_W_ONE.with(|c| c.set(true));
    let planted = identity(&shifted(b(5)), &infos());
    mp::FOLD_W_ONE.with(|c| c.set(false));
    assert_eq!(planted, (true, 2), "planted w = 1: SHIFT ACCEPTED (the weights are the guard)");
}

#[test]
fn c1a_fold_one_term_claims_are_refused_in_layer() {
    let row = Row::Batch("x_batch");
    // a 2nd claim of 1 term on the folded cell
    let e = bind(row, PE::zero(), 1, None, |l| {
        let (i, j) = l.folded[0];
        let t = l.d[i].terms[j].clone();
        l.d.push(LinClaim { terms: vec![t], value: gf(b(3)) });
    })
    .expect_err("1-term fold claim");
    assert!(e.starts_with(mp::NAME_VF_FOLD), "{e}");
    // the free final's Z-L7 claim cut to its 1 scalar term
    let e = bind(row, PE::zero(), 1, None, |l| {
        let last = l.d.last_mut().unwrap();
        last.terms.remove(0);
    })
    .expect_err("1-term Z-L7 claim");
    assert!(e.starts_with(mp::NAME_FINAL_MISMATCH), "{e}");
}

#[test]
fn c1a_fold_refused_by_name_off_the_dev_byte_and_off_the_list() {
    let row = Row::Batch("k_batch");
    let mut n = 0;
    for byte in [0x07u8, 0x00, 0x05, 0x06] {
        assert_eq!(bind(row, PE::zero(), 1, Some(byte), |_| {}), Err(refusal(MaskRefusal::Unmasked)), "byte {byte:#x}");
        n += 1;
    }
    assert_eq!(n, 4);
    #[cfg(feature = "stmt_dev")]
    assert_eq!(bind(row, PE::zero(), 1, Some(0xF4), |_| {}), Ok(1), "0xF4 binds");
    // an off-list site at 0xF4 with a clear field
    open(1, None, None);
    let e = unit_batch("normed_wide_join", Some(PE::zero()), 606).err();
    shut();
    assert_eq!(e.as_deref(), Some(mp::NAME_VF_SITE));
    // control: the same site with no clear field runs
    open(1, None, None);
    let ok = unit_batch("normed_wide_join", None, 606).is_ok();
    shut();
    assert!(ok);
}

#[test]
fn c1a_fold_planted_class_b_final_listed_as_class_a_is_refused_by_name() {
    // (a) a class B mm site (scores_mm.0) sent clear: off the list
    open(1, None, None);
    let e = unit_mm("scores_mm", Some(PE::zero()), PE::zero(), 707).err();
    shut();
    assert_eq!(e.as_deref(), Some(mp::NAME_VF_SITE), "scores_mm.0");
    // (b) av_mm.1 (class B) sent clear beside a listed av_mm.0
    open(1, None, None);
    let e = unit_mm("av_mm", Some(PE::zero()), b(1), 708).err();
    shut();
    assert_eq!(e, Some(refusal(MaskRefusal::ClearFinal)), "av_mm.1");
    // (c) the av_mm closing with its class B final 1 marked clear: the list refuses
    let (cl, _) = closings(Row::AvMm, PE::zero(), None).expect("run");
    mp::VF_PER_LAYER_TEST.with(|c| c.set(Some(1)));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = Some(pub_of(Some(Row::AvMm)).0));
    assert_eq!(mp::vf_check(&cl), Ok(1), "control: honest list");
    let mut bad = cl.clone();
    bad[0].clear[1] = Some(b(4));
    let e = mp::vf_check(&bad).expect_err("B as A");
    mp::VF_PER_LAYER_TEST.with(|c| c.set(None));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = None);
    assert!(e.starts_with(mp::NAME_VF_COUNT), "{e}");
    // (d) a clear final that is also a form (b) bound input
    let mut bad = cl.clone();
    bad[0].bound[0] = true;
    let e = mp::closing_claims(LN, &bad).err().expect("bound and clear");
    assert!(e.starts_with(mp::NAME_VF_BOUND), "{e}");
    assert!(mp::closing_claims(LN, &cl).is_ok(), "control: honest closings");
}

#[test]
fn c1a_fold_binds_by_public_place_a_class_b_unit_at_the_home_place_is_refused() {
    // control: av_mm at place 0 of the public order binds
    assert_eq!(bind(Row::AvMm, PE::zero(), 1, None, |_| {}), Ok(1));
    // the same clear av_mm.0 closing at a place whose public unit is scores_mm (class B)
    let (cl, _) = closings(Row::AvMm, PE::zero(), None).expect("run");
    let (l, mut n) = (layer_of(&cl), 0);
    open_as(1, None, (vec!["scores_mm", "free"], vec!["mm", "batch"]));
    let e = run_row(Row::AvMm, PE::zero()).and_then(|_| bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why));
    shut();
    let e = e.expect_err("class B place");
    assert!(e.starts_with(mp::NAME_VF_COUNT) && e.contains("scores_mm"), "{e}");
    n += 1;
    // a free unit at the class A place (nothing clear where av_mm.0 must be)
    let (cl, _) = closings(Row::Batch("x_batch"), PE::zero(), None).expect("run");
    let l = layer_of(&cl);
    open_as(1, None, (vec!["free", "x_batch"], vec!["batch", "batch"]));
    let e = run_row(Row::Batch("x_batch"), PE::zero()).and_then(|_| bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why));
    shut();
    let e = e.expect_err("class A place moved");
    assert!(e.starts_with(mp::NAME_VF_COUNT), "{e}");
    n += 1;
    assert_eq!(n, 2);
}

#[test]
fn c1a_class_a_list_matches_the_public_port_order() {
    let units = mp::port_units();
    assert_eq!(units.len(), 256);
    let mut n = 0;
    for &(s, kind, atom, per) in &mp::VF_AT_C1A {
        let at: Vec<usize> = (0..units.len()).filter(|&i| units[i] == s).collect();
        assert_eq!(at.len(), per, "{s}");
        assert!(at.iter().all(|&i| mp::verifier_site(units[i]) == kind), "{s} kind");
        // no class A final is the source of a class B edge
        assert!(!mp::formb_edge_list_full().iter().any(|e| at.contains(&e.0) && e.1 == atom), "{s}.{atom} is a form (b) source");
        n += per;
    }
    assert_eq!(n, mp::VF_PER_LAYER);
}

/// 1 class C row per kind (CLASSC-FINAL-CLEAR-C1A); delta 1 tampers the class C vf.
fn class_c_row(row: Row) {
    let n = n_clear(row);
    // control: the honest row binds and the opening equation holds
    assert_eq!(bind(row, PE::zero(), n, None, |_| {}), Ok(n), "honest binds");
    let (cl, infos) = closings(row, PE::zero(), None).expect("honest run");
    assert_eq!(cl[0].clear.iter().filter(|x| x.is_some()).count(), n);
    assert!(!cl[0].fold.is_zero(), "fold drawn after vf");
    assert_eq!(identity(&cl, &infos), (true, n), "honest value = S(g) + w kappa m");
    for delta in [b(1), PE::basis(1) + b(3)] {
        assert_eq!(bind(row, delta, n, None, |_| {}), Ok(n), "tampered binds (no new claim)");
        let (cl, infos) = closings(row, delta, None).expect("tampered run");
        let (ok, k) = identity(&cl, &infos);
        assert!(!ok && k == n, "tampered vf: value != S(g) + w kappa m over {k} terms");
    }
}

#[test]
fn c1a_class_c_q_rope_tampered_vf_fails_the_opening() {
    class_c_row(Row::Rope("q_rope"));
}

#[test]
fn c1a_class_c_k_rope_tampered_vf_fails_the_opening() {
    class_c_row(Row::Rope("k_rope"));
}

#[test]
fn c1a_class_c_swiglu_1_tampered_vf_fails_the_opening() {
    class_c_row(Row::SwigluC);
}

#[test]
fn c1a_class_c_clear_is_refused_by_name_off_the_dev_byte() {
    let mut n = 0;
    for (row, site, kind, atom) in [
        (Row::Rope("q_rope"), "q_rope", "rope", 0usize),
        (Row::Rope("k_rope"), "k_rope", "rope", 0),
        (Row::SwigluC, "swiglu", "hadamard", 1),
    ] {
        // control: accepted at 0xF4
        #[cfg(feature = "stmt_dev")]
        assert_eq!(bind(row, PE::zero(), n_clear(row), Some(0xF4), |_| {}), Ok(n_clear(row)), "{site} at 0xF4");
        for byte in [0x00u8, 0x04, 0x05, 0x06, 0x07] {
            // the unit with its masked block: the arm refuses by name
            assert_eq!(bind(row, PE::zero(), n_clear(row), Some(byte), |_| {}), Err(refusal(MaskRefusal::Unmasked)), "{site} {byte:#x}");
            // the clear field itself: the list guard refuses by name
            mp::set_statement_byte(byte);
            let e = mp::vf_gate(site, kind, atom, true).err().map(|e| e.why);
            mp::set_statement(false);
            assert_eq!(e.as_deref(), Some(mp::NAME_VF_BYTE), "{site}.{atom} {byte:#x}");
            n += 1;
        }
        mp::set_statement(true);
        assert_eq!(mp::vf_gate(site, kind, atom, true).map_err(|e| e.why), Ok(true), "control {site}.{atom}");
        mp::set_statement(false);
    }
    assert_eq!(n, 15, "3 kinds x 5 bytes");
}

#[test]
fn c1a_class_c_cell_is_in_exactly_one_claim() {
    let row = Row::Rope("k_rope");
    let e = bind(row, PE::zero(), 1, None, |l| {
        let (i, j) = l.folded[0];
        let t = l.d[i].terms[j].clone();
        l.d.push(LinClaim { terms: vec![t], value: gf(b(3)) });
    })
    .expect_err("1-term fold claim");
    assert!(e.starts_with(mp::NAME_VF_FOLD), "{e}");
    let (cl, _) = closings(row, PE::zero(), None).expect("run");
    let cc = mp::closing_claims(LN, &cl).expect("control: honest closings");
    assert_eq!((cc.folded.len(), cc.finals.len()), (1, 1), "folded, not a Z-L7 final");
    let mut bad = cl.clone();
    bad[0].bound[0] = true;
    let e = mp::closing_claims(LN, &bad).err().expect("bound and clear");
    assert!(e.starts_with(mp::NAME_VF_BOUND), "{e}");
    // a class C closing with its clear final dropped: the list refuses
    mp::VF_PER_LAYER_TEST.with(|c| c.set(Some(1)));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = Some(pub_of(Some(row)).0));
    assert_eq!(mp::vf_check(&cl), Ok(1), "control: honest list");
    let mut bad = cl.clone();
    bad[0].clear[0] = None;
    let e = mp::vf_check(&bad).expect_err("class C final not clear");
    mp::VF_PER_LAYER_TEST.with(|c| c.set(None));
    mp::VF_UNITS_TEST.with(|c| *c.borrow_mut() = None);
    assert!(e.starts_with(mp::NAME_VF_COUNT), "{e}");
}

#[test]
fn c1a_class_c_list_matches_the_public_port_order_and_counts() {
    let units = mp::port_units();
    let mut n = 0;
    for &(s, kind, atom, per) in &mp::VF_C_AT_C1A {
        let at: Vec<usize> = (0..units.len()).filter(|&i| units[i] == s).collect();
        assert_eq!(at.len(), per, "{s}");
        assert!(at.iter().all(|&i| mp::verifier_site(units[i]) == kind), "{s} kind");
        assert!(!mp::formb_edge_list_full().iter().any(|e| at.contains(&e.0) && e.1 == atom), "{s}.{atom} is a form (b) source");
        assert!(!mp::VF_AT_C1A.iter().any(|x| x.0 == s && x.2 == atom), "{s}.{atom} is also class A");
        n += per;
    }
    assert_eq!((n, mp::VF_C_PER_LAYER), (41, 41));
    // 126 clear of 417 finals per layer
    let finals: usize = units.iter().map(|u| if matches!(mp::verifier_site(u), "mm" | "hadamard") { 2 } else { 1 }).sum();
    assert_eq!((mp::vf_per_layer(), finals), (126, mp::FINALS_PER_LAYER));
    assert_eq!(mp::FINALS_PER_LAYER, 417);
    let listed: usize = mp::vf_list().iter().map(|x| x.3).sum();
    assert_eq!(listed, mp::VF_ALL_PER_LAYER);
    assert_eq!(mp::vf_atoms("swiglu"), vec![0, 1]);
}

/// (h3) a class B site given clear is refused by vf_gate; control: av_mm.0 is listed.
#[test]
fn c1a_class_b_site_given_clear_is_refused_by_vf_gate() {
    mp::set_statement(true);
    let ok = mp::vf_gate("av_mm", "mm", 0, true).map_err(|e| e.why);
    let mut n = 0;
    for (site, kind, atom) in [("scores_mm", "mm", 0usize), ("scores_mm", "mm", 1), ("av_mm", "mm", 1)] {
        let e = mp::vf_gate(site, kind, atom, true).err().map(|e| e.why);
        assert_eq!(e.as_deref(), Some(mp::NAME_VF_SITE), "{site}.{atom}");
        n += 1;
    }
    mp::set_statement(false);
    assert_eq!(ok, Ok(true), "control: av_mm.0");
    assert_eq!(n, 3);
}

/// (h3) the full layer list: 40 of 41 class C clear, or 1 surplus clear final, is refused.
#[test]
fn c1a_class_c_count_off_by_one_is_refused_by_vf_check() {
    let cl = full_layer();
    assert_eq!(mp::vf_check(&cl), Ok(mp::VF_ALL_PER_LAYER), "control: 126 clear");
    let mut n = 0;
    // 1 class C final of each kind not clear: 40 of 41
    for (site, atom) in [("q_rope", 0usize), ("k_rope", 0), ("swiglu", 1)] {
        let mut bad = cl.clone();
        let i = bad.iter().position(|c| c.call == site).expect("site in layer");
        assert!(bad[i].clear[atom].take().is_some(), "{site}.{atom} was clear");
        assert_eq!(clear_on(&bad, &mp::VF_C_AT_C1A), mp::VF_C_PER_LAYER - 1);
        let e = mp::vf_check(&bad).expect_err("40 of 41");
        assert!(e.starts_with(mp::NAME_VF_COUNT), "{site}: {e}");
        n += 1;
    }
    // 1 surplus clear final on a class B final
    for (site, atom) in [("scores_mm", 0usize), ("av_mm", 1)] {
        let mut bad = cl.clone();
        let i = bad.iter().position(|c| c.call == site).expect("site in layer");
        assert!(bad[i].clear[atom].replace(b(5)).is_none(), "{site}.{atom} was not clear");
        let e = mp::vf_check(&bad).expect_err("surplus");
        assert!(e.starts_with(mp::NAME_VF_COUNT), "{site}: {e}");
        n += 1;
    }
    assert_eq!(n, 5);
}

/// (h4) a SHIFT between swiglu.0 (class A) and swiglu.1 (class C) of 1 unit fails the
/// opening under w = alpha^(i+1); the planted w = 1 accepts it.
#[test]
fn c1a_class_c_fold_shift_needs_distinct_weights() {
    let (cl, infos) = closings(Row::SwigluC, PE::zero(), None).expect("run");
    let vf: Vec<PE> = cl[0].clear.iter().map(|x| x.expect("swiglu.0 and .1 clear")).collect();
    let shifted = |d: PE| {
        let mut c = cl.clone();
        c[0].clear = vec![Some(vf[0] + d), Some(vf[1] - d)];
        c
    };
    assert_eq!(identity(&shifted(PE::zero()), &infos), (true, 2), "control: honest pair holds");
    assert_eq!(identity(&shifted(b(5)), &infos), (false, 2), "SHIFT refused");
    assert_eq!(identity(&shifted(PE::basis(1) + b(3)), &infos), (false, 2), "SHIFT off the base field refused");
    mp::FOLD_W_ONE.with(|c| c.set(true));
    let planted = identity(&shifted(b(5)), &infos);
    mp::FOLD_W_ONE.with(|c| c.set(false));
    assert_eq!(planted, (true, 2), "planted w = 1: SHIFT ACCEPTED (the weights are the guard)");
}

/// (h5) RED-MC1, prover side: the prover sends each class C final clear, so it is
/// folded and never a residual final; control: the same final unsent is residual.
#[test]
fn c1a_class_c_final_is_never_residual_on_the_prover_side() {
    let mut n = 0;
    for (row, atom) in [(Row::Rope("q_rope"), 0usize), (Row::Rope("k_rope"), 0), (Row::Swiglu, 1), (Row::SwigluC, 1)] {
        let (cl, _) = closings(row, PE::zero(), None).expect("honest run");
        assert!(cl[0].clear[atom].is_some(), "class C final {atom} sent clear");
        // place 0 holds the class C unit: its final atom is q = atom of the layer
        let cell = scal_group_cell(LN, atom as u64);
        let cc = mp::closing_claims(LN, &cl).expect("closings");
        assert!(cc.folded.contains(&(LAYER, cell)), "folded");
        assert!(!cc.finals.iter().any(|f| f.cell == cell), "no residual class C final");
        let mut bad = cl.clone();
        bad[0].clear[atom] = None;
        let cc = mp::closing_claims(LN, &bad).expect("closings");
        assert!(cc.finals.iter().any(|f| f.cell == cell && f.q == atom as u64), "control: unsent is residual");
        n += 1;
    }
    let cc = mp::closing_claims(LN, &full_layer()).expect("full layer closings");
    assert_eq!((cc.finals.len(), cc.folded.len()), (0, mp::VF_ALL_PER_LAYER), "full layer: 0 residual");
    assert_eq!(n, 4);
}

/// 1 full public layer (256 units) at the C1a list: class A and C finals clear,
/// every form (b) source bound at its receiver, nothing else.
fn full_layer() -> Vec<mp::Closing> {
    let list = mp::vf_list();
    let mut cl: Vec<mp::Closing> = mp::port_units()
        .iter()
        .enumerate()
        .map(|(i, &u)| {
            let site = mp::verifier_site(u);
            let k = if matches!(site, "mm" | "hadamard") { 2 } else { 1 };
            let clear: Vec<Option<PE>> =
                (0..k).map(|a| list.iter().any(|x| x.0 == u && x.1 == site && x.2 == a).then(|| b(900 + i as u64))).collect();
            let fold = if clear.iter().any(|x| x.is_some()) { b(77) + PE::basis(1) } else { PE::zero() };
            let i = i as u64;
            mp::Closing {
                site,
                eps: b(3),
                point: vec![b(5 + i)],
                v: b(1),
                sigma: b(7 + i),
                kappas: (0..k).map(|a| b(11 + a as u64)).collect(),
                finals: (0..k).map(|a| b(1000 + 2 * i + a as u64)).collect(),
                layer: Some(LAYER),
                edges: vec![],
                bound: vec![false; k],
                edge_err: None,
                call: u,
                clear,
                fold,
                degs: vec![2],
            }
        })
        .collect();
    for (s, a, d, _) in mp::formb_edge_list_full() {
        cl[s].bound[a] = true;
        cl[d].edges.push((s, a, b(1)));
    }
    cl
}

/// The sigma claims of `cc` on the verifier side (no Z-L7 claims: 0 residual finals).
fn lin_of(cc: &mp::ClosingClaims) -> Vec<LinClaim> {
    let term = |t: &crate::fasr_next::msc::LinTerm<PE>| cv::verify::LinTerm {
        oracle: t.oracle,
        offset: t.offset,
        log_size: t.log_size,
        point: t.point.iter().map(|x| gf(*x)).collect(),
        coef: gf(t.coef),
    };
    cc.lin.iter().map(|(_, c)| LinClaim { terms: c.terms.iter().map(term).collect(), value: gf(c.value) }).collect()
}

/// Clear finals of `cl` on list `l` (class A or class C).
fn clear_on(cl: &[mp::Closing], l: &[(&str, &str, usize, usize)]) -> usize {
    cl.iter().map(|c| (0..c.clear.len()).filter(|&a| c.clear[a].is_some() && l.iter().any(|x| x.0 == c.call && x.2 == a)).count()).sum()
}

/// (t1) n_lin per O_l at C1a: 256 sigma claims + 0 residual; a full 0xF4 layer binds.
#[test]
fn c1a_full_layer_partition_and_n_lin_per_layer() {
    let cl = full_layer();
    let cc = mp::closing_claims(LN, &cl).expect("full layer closings");
    let (a, c) = (clear_on(&cl, &mp::VF_AT_C1A), clear_on(&cl, &mp::VF_C_AT_C1A));
    let n_lin = cc.lin.len() + cc.finals.len();
    eprintln!(
        "C1A_NLIN n_lin={n_lin} units={} bound_b={} folded_a={a} folded_c={c} residual={} finals={}",
        cc.lin.len(),
        cc.bound.len(),
        cc.finals.len(),
        mp::finals_per_layer()
    );
    assert_eq!((a, c), (mp::VF_PER_LAYER, mp::VF_C_PER_LAYER));
    assert_eq!((cc.bound.len(), cc.folded.len(), cc.finals.len()), (mp::FORMB_B_PER_LAYER, mp::VF_ALL_PER_LAYER, 0));
    assert_eq!((mp::finals_per_layer(), mp::FINALS_PER_LAYER), (417, 417));
    assert_eq!((n_lin, mp::port_units().len()), (256, 256), "n_lin per O_l = units + 0 residual");
    assert_eq!(mp::final_partition(&cc, LN), Ok(mp::FINALS_PER_LAYER));
    let d = lin_of(&cc);
    mp::set_statement_byte(0xF4);
    let on = mp::statement();
    let r = bind_final_scalar_claims(&cc, LN, &d);
    mp::set_statement(false);
    // the DEV byte is on only with stmt_dev
    if on {
        assert_eq!(r, Ok(0), "full 0xF4 layer binds with 0 residual");
    }
    // the same layer with the statement on by the switch
    mp::set_statement(true);
    let r = bind_final_scalar_claims(&cc, LN, &d);
    mp::set_statement(false);
    assert_eq!(r, Ok(0), "full layer binds with 0 residual");
}

/// (t2) a final missing from the partition, or in it twice, is refused by name.
#[test]
fn c1a_full_layer_final_dropped_or_doubled_is_refused_by_partition() {
    let cl = full_layer();
    let cc = mp::closing_claims(LN, &cl).expect("full layer closings");
    let d = lin_of(&cc);
    mp::set_statement(true);
    assert_eq!(bind_final_scalar_claims(&cc, LN, &d), Ok(0), "control: honest layer");
    let mut n = 0;
    // 1 bound final dropped with its edge term: every other check still holds
    let mut gone = parts(&cc);
    let (_, cell) = gone.bound.remove(0);
    let mut d1 = d.clone();
    for c in d1.iter_mut() {
        c.terms.retain(|t| !(t.log_size == 2 && t.offset == cell));
    }
    let e = bind_final_scalar_claims(&gone, LN, &d1).expect_err("bound final dropped");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    // 1 folded final dropped with its term
    let mut gone = parts(&cc);
    let (_, cell) = gone.folded.remove(0);
    let mut d1 = d.clone();
    for c in d1.iter_mut() {
        c.terms.retain(|t| !(t.log_size == 2 && t.offset == cell));
    }
    let e = bind_final_scalar_claims(&gone, LN, &d1).expect_err("folded final dropped");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    // 1 cell both folded and bound
    let mut two = parts(&cc);
    let x = two.folded[0];
    two.bound.push(x);
    let e = bind_final_scalar_claims(&two, LN, &d).expect_err("cell in 2 sets");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    mp::set_statement(false);
    assert_eq!(n, 3);
}

/// (t2b) a final in 2 of the 3 lists (bound, folded, residual) is refused by name;
/// the public count 417 is the verifier's constant, never read from the proof.
#[test]
fn c1a_full_layer_final_in_two_lists_is_refused_by_partition() {
    let cc = mp::closing_claims(LN, &full_layer()).expect("full layer closings");
    assert_eq!(mp::finals_per_layer(), mp::FINALS_PER_LAYER);
    assert_eq!(mp::final_partition(&cc, LN), Ok(mp::FINALS_PER_LAYER), "control: honest layer");
    let e = mp::final_partition(&cc, 19).expect_err("main oracle with no layer slot");
    assert!(e.starts_with(mp::NAME_SLOT_SHAPE) && !e.contains(mp::NAME_CLOSING_UNBOUND), "{e}");
    let res = |(layer, cell): (u32, u64)| {
        let q = (0..mp::FINALS_PER_LAYER as u64).find(|&q| scal_group_cell(LN, q) == cell).expect("public cell");
        mp::FinalScalar { layer, q, cell, kappa: b(11), value: b(1) }
    };
    let mut n = 0;
    let mut two = parts(&cc);
    two.bound.push(cc.folded[0]);
    let e = mp::final_partition(&two, LN).expect_err("bound and folded");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    let mut two = parts(&cc);
    two.finals.push(res(cc.folded[0]));
    let e = mp::final_partition(&two, LN).expect_err("folded and residual");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    let mut two = parts(&cc);
    two.finals.push(res(cc.bound[0]));
    let e = mp::final_partition(&two, LN).expect_err("bound and residual");
    assert!(e.starts_with(mp::NAME_FINAL_PARTITION), "{e}");
    n += 1;
    assert_eq!(n, 3);
}

/// (t4) an empty residual list stays refused off 0xF4, and at 0xF4 with nothing folded or bound.
#[test]
fn c1a_empty_finals_refused_off_0xf4_and_with_no_partition() {
    let cl = full_layer();
    let cc = mp::closing_claims(LN, &cl).expect("full layer closings");
    let d = lin_of(&cc);
    let mut n = 0;
    for byte in [0x00u8, 0x04, 0x07] {
        mp::set_statement_byte(byte);
        assert!(!mp::statement(), "{byte:#x} is off");
        assert_eq!(bind_final_scalar_claims(&cc, LN, &d), Err(mp::NAME_FINAL_NONE.to_string()), "{byte:#x}");
        n += 1;
    }
    mp::set_statement(true);
    let none = mp::ClosingClaims { lin: vec![], finals: vec![], bound: vec![], folded: vec![] };
    assert_eq!(bind_final_scalar_claims(&none, LN, &d), Err(mp::NAME_FINAL_NONE.to_string()), "0xF4, nothing");
    n += 1;
    // control: the full layer binds at 0xF4
    assert_eq!(bind_final_scalar_claims(&cc, LN, &d), Ok(0));
    mp::set_statement(false);
    assert_eq!(n, 4);
}

/// T-E25-IN-1: on the full 417 list the prover homes 2 port scalars at each other's q
/// (all else honest). The swapped layer still partitions (same cell set), so the
/// refusal is the byte bind of the closings to the verifier's own derivation.
/// PRODUCTION FRAME (set against src/resident/model/sound.rs:2478 absorb_br14 head, :2532 set_layer):
/// setup calls: clr67_tests.rs:682 full_layer (the 417-cell layer through the arms, as the prover
/// registers it) -> masked_port.rs:561 closing_claims, masked_port.rs:510 final_partition and
/// :681 bind_layer_lin. Differs from production: the closings are swapped after registration,
/// not by a prover edit of the transcript; no set_layer (layer fixed by full_layer).
#[test]
fn c1a_full_layer_two_scalars_homed_at_each_others_q_are_refused() {
    let honest = full_layer();
    let cc = mp::closing_claims(LN, &honest).expect("full layer closings");
    let have_of = |cl: &[mp::Closing]| -> Vec<(Vec<u8>, bool)> {
        mp::closing_claims(LN, cl).unwrap().lin.iter().map(|(_, c)| (c.canonical().encode(), true)).collect()
    };
    let blocks_of = |cl: &[mp::Closing]| -> Vec<u64> {
        let mut v = Vec::new();
        let mut r_i = 0u64;
        for c in cl {
            for j in 0..c.point.len() as u64 {
                v.push(round_frame_cell(LN, r_i, j) - slot_base(LN));
            }
            r_i += c.point.len() as u64;
        }
        v
    };
    let (have, blocks) = (have_of(&honest), blocks_of(&honest));
    // control: 417 cells, 256 claims, the honest layer is bound
    assert_eq!(mp::final_partition(&cc, LN), Ok(417));
    assert_eq!((have.len(), cc.bound.len() + cc.folded.len() + cc.finals.len()), (256, 417));
    assert_eq!(mp::bind_layer_lin(LN, &honest, &have, &blocks), Ok(()), "control: honest bound");
    // the 2 homes: 1-final closings of a different clear class, so their q cells swap
    let i = honest.iter().position(|c| c.finals.len() == 1 && c.clear[0].is_some()).expect("a clear 1-final closing");
    let j = honest.iter().position(|c| c.finals.len() == 1 && c.clear[0].is_none() && c.bound[0]).expect("a bound 1-final closing");
    let mut bad = honest.clone();
    bad.swap(i, j);
    let cc_bad = mp::closing_claims(LN, &bad).expect("swapped closings");
    assert_eq!(mp::final_partition(&cc_bad, LN), Ok(417), "a pure swap keeps the cell set");
    let have_bad = have_of(&bad);
    assert_ne!(have_bad, have, "the swap moved a claim (positive control)");
    // the prover's list `have_bad` against the verifier's own closings
    let e = mp::bind_layer_lin(LN, &honest, &have_bad, &blocks).expect_err("swapped homes accepted");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "{e}");
    // the other direction: the verifier derives the swapped order, the prover is honest
    let e = mp::bind_layer_lin(LN, &bad, &have, &blocks_of(&bad)).expect_err("honest list vs swapped order");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "{e}");
}

/// A masked rowscale unit (1 masked final, the table x); the scale vector is clear.
fn unit_rowscale(seed: u64) -> Result<Info, String> {
    let (nr, nc) = (3usize, 2usize);
    let scale: Vec<Goldilocks> = (0..1usize << nr).map(|i| Goldilocks::from(2 + 3 * i as u64 + seed)).collect();
    let x = tab(nr, seed + 30);
    let (r_c, r_r) = (pts(nc, seed + 40), pts(nr, seed + 50));
    let u: Vec<PE> = eq_weights_ext(&r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let value = u.iter().zip(&x).fold(PE::zero(), |a, (w, v)| a + *w * *v);
    let claim = EvalClaim { point: r_c.iter().chain(&r_r).copied().collect(), value };
    let ms = vec![b(seed + 5)];
    let mut tp = tr();
    crate::resident::reduce::absorb_row_scales(&mut tp, &scale);
    let (unit, s_g, _, _, f_g) = prove_m(&mut tp, &u, &[x], &ms, nr, 2, seed + 600);
    let p = crate::resident::reduce::RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: PE::zero(),
        x_final: PE::zero(),
        masked: Some(unit),
    };
    mp::rowscale(&scale, None, nr, nc, &claim, &mut tr(), &p).map_err(|e| e.why)?;
    Ok(Info { s_g, ms, f_g })
}

/// T-S11: a masked-summand prover with nonzero inner masks closes as 1 sigma = S(g)
/// claim at weight 1 plus 1 scalar claim per masked final. The per-atom weight form
/// (eps * the masked summand in the closing value) is refused. 5 arm kinds.
#[test]
fn c1a_t_s11_masked_summand_closing_is_sigma_plus_one_scalar_per_final_on_5_arms() {
    let blocks_of = |cl: &[mp::Closing]| -> Vec<u64> {
        let mut r_i = 0u64;
        let mut v = Vec::new();
        for c in cl {
            for j in 0..c.point.len() as u64 {
                v.push(round_frame_cell(LN, r_i, j) - slot_base(LN));
            }
            r_i += c.point.len() as u64;
        }
        v
    };
    let have_of = |cl: &[mp::Closing]| -> Vec<(Vec<u8>, bool)> {
        mp::closing_claims(LN, cl).unwrap().lin.iter().map(|(_, c)| (c.canonical().encode(), true)).collect()
    };
    // (name, closings, infos); the unit under test is closing 0, info 0
    let mut arms: Vec<(&str, Vec<mp::Closing>, Vec<Info>)> = Vec::new();
    for (name, row) in [("batch", Row::Batch("q_join")), ("hadamard", Row::Swiglu), ("mm", Row::AvMm), ("rope", Row::Rope("q_rope"))] {
        let (cl, infos) = closings(row, PE::zero(), None).expect("honest run");
        arms.push((name, cl, infos));
    }
    open_as(0, None, (vec!["free"], vec!["batch"]));
    let rs = unit_rowscale(7).and_then(|i0| unit_batch("batch", None, 404).map(|(_, i1, _)| vec![i0, i1]));
    let cl = mp::take_layer_closings(LAYER);
    shut();
    arms.push(("rowscale", cl, rs.expect("rowscale run")));
    assert_eq!(arms.len(), 5);
    let mut masked_finals = 0usize;
    for (name, cl, infos) in &arms {
        let cc = mp::closing_claims(LN, cl).expect("closing claims");
        // 1 sigma claim per closing, 1 scalar cell per masked final of the proof
        let n_ms: usize = infos.iter().map(|i| i.ms.len()).sum();
        assert!(infos[0].ms.iter().all(|m| !m.is_zero()), "{name}: nonzero inner masks");
        assert_eq!(cc.lin.len(), infos.len(), "{name}: 1 sigma claim per unit");
        assert_eq!(cc.finals.len() + cc.folded.len() + cc.bound.len(), n_ms, "{name}: 1 scalar claim per masked final");
        let (ok, _) = identity(cl, infos);
        let honest_ok = if cc.folded.is_empty() { cl.iter().zip(infos).all(|(c, i)| c.sigma == i.s_g) } else { ok };
        assert!(honest_ok, "{name}: closing value is S(g) (+ the folded scalar terms)");
        // plant: the per-atom weight form, eps * the masked summand, in the closing value
        let mut bad = cl.clone();
        let eps = bad[0].eps;
        bad[0].sigma += eps * infos[0].f_g;
        assert!(!infos[0].f_g.is_zero(), "{name}: the planted term is nonzero");
        let plant_ok = if cc.folded.is_empty() { bad[0].sigma == infos[0].s_g } else { identity(&bad, infos).0 };
        assert!(!plant_ok, "{name}: per-atom weight form held the closing identity");
        // composed: the prover's list with the planted claim against the verifier's closings
        let (blocks, have) = (blocks_of(cl), have_of(cl));
        assert_eq!(mp::bind_layer_lin(LN, cl, &have, &blocks), Ok(()), "{name}: control binds");
        let e = mp::bind_layer_lin(LN, cl, &have_of(&bad), &blocks).expect_err("planted closing accepted");
        assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "{name}: {e}");
        masked_finals += n_ms;
    }
    eprintln!("C1A_TS11 arms=5 masked_finals={masked_finals}");
    assert!(masked_finals >= 5);
}

/// A copy of the bound and folded sets of `cc` (0 residual finals; lin unread here).
fn parts(cc: &mp::ClosingClaims) -> mp::ClosingClaims {
    assert!(cc.finals.is_empty());
    mp::ClosingClaims { lin: vec![], finals: vec![], bound: cc.bound.clone(), folded: cc.folded.clone() }
}

mod llcall_tests;

// Z2-A1 (D-27F): the same composed rows at the C1b DEV byte 0xF5. A clear final binds while its
// part (6 av_mm, 7 other class A, 8 class C) is on CLEAR_AT_C1B; off the list the real masked arm
// refuses it by the name of the part. 0xF4 never reads the list.
const F5: u8 = 0xF5;

#[test]
fn c1b_composed_rows_bind_at_0xf5_and_refuse_by_part_name_when_off_the_list() {
    use mp::ClearPart::{AvFinal, ClassC, VfinalA};
    let mut table: Vec<(Row, Vec<mp::ClearPart>)> = BATCH_SITES.iter().map(|&s| (Row::Batch(s), vec![VfinalA])).collect();
    table.push((Row::AvMm, vec![AvFinal]));
    table.push((Row::Swiglu, vec![VfinalA, ClassC]));
    table.push((Row::SwigluC, vec![VfinalA, ClassC]));
    table.push((Row::Rope("q_rope"), vec![ClassC]));
    table.push((Row::Rope("k_rope"), vec![ClassC]));
    let (mut refused, mut passed, mut f4) = (0usize, 0usize, 0usize);
    for (row, parts) in &table {
        let n = n_clear(*row);
        assert_eq!(bind(*row, PE::zero(), n, Some(F5), |_| {}), Ok(n), "{} binds at 0xF5 on the full list", rname(*row));
        passed += 1;
        for p in mp::ClearPart::ALL {
            let _g = mp::C1bListGuard::without(&[p]);
            let got = bind(*row, PE::zero(), n, Some(F5), |_| {});
            if parts.contains(&p) {
                assert_eq!(got, Err(p.name().to_string()), "{} with part {} off the list", rname(*row), p.number());
                refused += 1;
            } else {
                assert_eq!(got, Ok(n), "{} is not part {}", rname(*row), p.number());
                passed += 1;
            }
        }
        // 0xF4 with the whole list gone: unchanged
        let _g = mp::C1bListGuard::without(&mp::ClearPart::ALL);
        assert_eq!(bind(*row, PE::zero(), n, Some(0xF4), |_| {}), Ok(n), "{} at 0xF4 ignores CLEAR_AT_C1B", rname(*row));
        f4 += 1;
    }
    // 7 batch sites (1 part) + av_mm (1) + 2 swiglu rows (2 each) + 2 rope rows (1 each)
    assert_eq!((refused, f4), (7 + 1 + 4 + 2, table.len()));
    assert_eq!(passed + refused, table.len() * 14, "1 control + 13 parts per row");
    // a tampered vf still fails the opening at 0xF5 (the fold is the C1a one)
    let (cl, infos) = closings(Row::Batch("k_batch"), b(1), Some(F5)).expect("tampered run at 0xF5");
    let (ok, k) = identity(&cl, &infos);
    assert!(!ok && k == 1, "tampered vf at 0xF5: value != S(g) + w kappa m");
}

#[test]
fn c1b_full_layer_vf_check_per_part_at_0xf5() {
    use mp::ClearPart::{AvFinal, ClassC, VfinalA};
    let cl = full_layer();
    let want = [(AvFinal, 32usize), (VfinalA, 85 - 32), (ClassC, 41)];
    assert_eq!(want.iter().map(|x| x.1).sum::<usize>(), mp::VF_ALL_PER_LAYER);
    mp::set_statement_byte(F5);
    assert_eq!(mp::vf_check(&cl), Ok(mp::VF_ALL_PER_LAYER), "full layer, full list at 0xF5");
    let mut by_part = std::collections::BTreeMap::new();
    for c in &cl {
        for (a, v) in c.clear.iter().enumerate() {
            if v.is_some() {
                *by_part.entry(mp::vf_part(c.call, c.site, a).map(|p| p.number())).or_insert(0usize) += 1;
            }
        }
    }
    for (p, n) in want {
        assert_eq!(by_part.get(&Some(p.number())), Some(&n), "part {} clear finals per layer", p.number());
        let _g = mp::C1bListGuard::without(&[p]);
        assert_eq!(mp::vf_check(&cl), Err(p.name().to_string()), "part {} off the list", p.number());
        mp::set_statement_byte(0xF4);
        assert_eq!(mp::vf_check(&cl), Ok(mp::VF_ALL_PER_LAYER), "0xF4 ignores the list");
        mp::set_statement_byte(F5);
    }
    assert_eq!(by_part.len(), 3);
    mp::set_statement_byte(0);
    mp::set_statement(false);
}
