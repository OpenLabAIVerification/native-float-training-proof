//! MSC form D and linear claim tests (spec v1.4.3 11.6 (b), (d) to (g)).
//! The verifier glue is `super`; the toy prover here is test-only and is
//! written from the spec text, with the transcript steps spelled out.
//! Round form (b) (spec 11.9b (b)) and the slot base of the layout in use
//! (ZKV). F-MSC1, F-MSC2, F-MSC3, U-MSC4, KAT-MSC1, and one forgery per new site
//! with the refusal site asserted, a kill check and an honest twin.

use super::*;
use crate::fasr_next::field::{canon, eq_eval, gl3::Gl3, interp_at};
use crate::fasr_next::fs::{Blake3Chain, FsChain, ext_bytes};
use crate::fasr_next::site::{clear_reject, last_reject, mutate, set_late_mu_t, set_late_root6, set_v141_point};
use crate::fasr_next::tags::{SC_CH, SC_ROUND};
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

type C = Gl3;

/// The MSC slot of `PE(1, 4096, 16)` (8,912,896) and of `PE(1, 128, *)`
/// (786,432): the 2 registered bases (spec 11.4 (l)).
fn lay() -> MscLayout {
    MscLayout::pe(4096, 16).unwrap()
}

fn lay128() -> MscLayout {
    MscLayout::pe(128, 1).unwrap()
}

/// Base 0, for cell positions relative to a block.
const REL: MscLayout = MscLayout { base: 0, cells: MSC_SLOT_CELLS };

// ---------------------------------------------------------------- KAT

fn hex_e(s: &str) -> C {
    let v: Vec<u64> = s
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .map(|h| u64::from_str_radix(h, 16).unwrap())
        .collect();
    C::from_coords(&v.iter().map(|&x| B::from(x)).collect::<Vec<_>>()).unwrap()
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let k = format!("{key}=");
    let at = line.find(&k).unwrap_or_else(|| panic!("no {key} in {line}")) + k.len();
    let rest = &line[at..];
    if rest.starts_with('[') {
        &rest[..rest.find(']').unwrap() + 1]
    } else {
        rest.split(' ').next().unwrap()
    }
}

const KAT: &str = include_str!("kat_msc1_v1.txt");

#[test]
fn kat_msc1_terms_sorted_bytes_and_weights_are_byte_equal() {
    let x = C::basis(1);
    let mut checked = (0, 0, 0);
    for gl in KAT.lines().filter(|l| l.starts_with("G ")) {
        let name = field(gl, "name");
        let g = hex_e(field(gl, "g"));
        let n_terms: usize = field(gl, "terms").parse().unwrap();
        let ts = block_terms(g, lay().base()).unwrap();
        assert_eq!(ts.len(), n_terms, "{name}");
        let sorted: Vec<&str> = KAT.lines().filter(|l| l.starts_with(&format!("SORTED {name} "))).collect();
        assert_eq!(sorted.len(), n_terms);
        for l in &sorted {
            let rank: usize = field(l, "rank").parse().unwrap();
            assert_eq!(ts[rank].encode(), hex_bytes(field(l, "bytes")), "{name} sorted rank {rank}");
            // the TERM line of the same term rebuilds the same bytes
            let n = field(l, "term");
            let tl = KAT.lines().find(|t| t.starts_with(&format!("TERM {name} n={n} "))).unwrap();
            let pts: Vec<C> = field(tl, "point")
                .trim_matches(|c| c == '[' || c == ']')
                .split("),(")
                .map(hex_e)
                .collect();
            let t = LinTerm { oracle: 6, offset: lay().base(), log_size: 4, point: pts, coef: hex_e(field(tl, "coef")) };
            assert_eq!(t, ts[rank], "{name} term {n}");
            checked.0 += 1;
        }
        for wl in KAT.lines().filter(|l| l.starts_with(&format!("W {name} "))) {
            let i: usize = field(wl, "i").parse().unwrap();
            let (pos, t) = (i & 3, i >> 2);
            let direct = hex_e(field(wl, "direct"));
            let by_terms = hex_e(field(wl, "terms"));
            let formula = (0..pos.count_ones()).fold(C::one(), |a, _| a * g) * (0..t).fold(C::one(), |a, _| a * x);
            let bits: Vec<C> = (0..4).map(|b| C::from_base(B::from(((i >> b) & 1) as u64))).collect();
            let mine = ts.iter().fold(C::zero(), |a, tm| a + tm.coef * eq_eval(&tm.point, &bits).unwrap());
            assert_eq!(formula, direct, "{name} cell {i} formula");
            assert_eq!(mine, direct, "{name} cell {i} from my terms");
            assert_eq!(mine, by_terms, "{name} cell {i} KAT terms");
            checked.1 += 1;
        }
        checked.2 += 1;
    }
    assert_eq!(checked, (6, 48, 3), "terms, weights, G blocks read from the KAT");
}

#[test]
fn kat_msc1_cell_map_matches_mask_cell() {
    let mut n = 0;
    for l in KAT.lines().filter(|l| l.starts_with("CELL ")) {
        let g = |k: &str| -> u64 { field(l, k).parse().unwrap() };
        let (j, e, t) = (g("j"), g("e") as usize, g("t") as usize);
        assert_eq!(mask_cell(&lay(), 100, j, e, t), g("cell"), "{l}");
        assert_eq!(g("c"), 3 * (3 * j + e as u64) + t as u64);
        n += 1;
    }
    assert_eq!(n, 153);
    assert!(KAT.contains("ROUNDS total=34 slot_end_cell=8913440"));
}

#[test]
fn u_msc4_four_terms_at_g_minus_1_give_the_kat_2_weights() {
    let g = -C::one();
    assert!((C::one() + g).is_zero());
    assert!((C::one() + g).inverse().is_none(), "the 1-term formula has no inverse here");
    let ts = block_terms(g, lay().base()).unwrap();
    assert_eq!(ts.len(), 4);
    let p1 = canon(-B::from(1u64));
    for i in 0..16usize {
        let bits: Vec<C> = (0..4).map(|b| C::from_base(B::from(((i >> b) & 1) as u64))).collect();
        let w = ts.iter().fold(C::zero(), |a, t| a + t.coef * eq_eval(&t.point, &bits).unwrap());
        let (pos, t) = (i & 3, i >> 2);
        let sign = if pos == 1 || pos == 2 { -C::one() } else { C::one() };
        let want = sign * (0..t).fold(C::one(), |a, _| a * C::basis(1));
        assert_eq!(w, want, "cell {i}");
    }
    assert_eq!(p1, 0xffffffff00000000);
    let ts1 = block_terms(C::from_coords(&[B::from(3u64), B::from(1u64), B::from(4u64)]).unwrap(), 0).unwrap();
    assert_eq!(ts1.len(), 1);
}

// ------------------------------------------------------------- toy data

fn rnd(tag: u64, i: u64) -> B {
    let h = blake3::hash(&[tag.to_le_bytes(), i.to_le_bytes()].concat());
    B::from(u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap()))
}

fn rnd_e(tag: u64, i: u64) -> C {
    C::from_coords(&[rnd(tag, 3 * i), rnd(tag, 3 * i + 1), rnd(tag, 3 * i + 2)]).unwrap()
}

fn pow2(n: usize) -> C {
    C::from_base(B::from(1u64 << n))
}

#[derive(Clone)]
struct Inst {
    k: usize,
    first: u64,
    w_off: u64,
    a: Vec<B>,
    w: Vec<B>,
    /// The chain runs on this `w` in the wrong-weight forgery.
    w_alt: Vec<B>,
    cells: Vec<[B; 16]>,
}

fn mk_inst(seed: u64, k: usize, first: u64, w_off: u64, junk: bool) -> Inst {
    let n = 1u64 << k;
    let a = (0..n).map(|i| rnd(seed, i)).collect();
    let w = (0..n).map(|i| rnd(seed + 1, i)).collect();
    let w_alt = (0..n).map(|i| rnd(seed + 2, i)).collect();
    let mut cells = Vec::new();
    for j in 0..k as u64 {
        let mut c = [B::from(0u64); 16];
        for e in 0..3usize {
            for t in 0..3usize {
                c[mask_cell(&REL, 0, 0, e, t) as usize] = rnd(seed + 3, 9 * j + 3 * e as u64 + t as u64);
            }
        }
        if junk {
            c[2] = rnd(seed + 4, j);
            c[6] = rnd(seed + 5, j);
            c[12] = rnd(seed + 6, j);
            c[15] = rnd(seed + 7, j);
        }
        cells.push(c);
    }
    Inst { k, first, w_off, a, w, w_alt, cells }
}

/// Effective mask coefficients of 1 block: `c_b = sum_t cell(b + 4t) X^t`,
/// `e_0 = c_0`, `e_1 = c_1 + c_2`, `e_2 = c_3`.
fn eff(c: &[B; 16]) -> [C; 3] {
    let x = C::basis(1);
    let cb = |b: usize| (0..4).fold(C::zero(), |s, t| s + C::from_base(c[b + 4 * t]) * (0..t).fold(C::one(), |a, _| a * x));
    [cb(0), cb(1) + cb(2), cb(3)]
}

fn ev(s: &[C; 3], t: C) -> C {
    s[0] + t * (s[1] + t * s[2])
}

fn sum_g(a: &[B], w: &[B]) -> C {
    a.iter().zip(w).fold(C::zero(), |s, (&x, &y)| s + C::from_base(x * y))
}

fn sum_mask(effs: &[[C; 3]]) -> C {
    let k = effs.len();
    effs.iter().fold(C::zero(), |s, e| s + pow2(k - 1) * (ev(e, C::zero()) + ev(e, C::one())))
}

fn chain() -> Blake3Chain {
    Blake3Chain::new(b"msc-test", 0, C::FIELD_ID, &[0u8; 32])
}

#[derive(Clone, Default)]
struct Store {
    m: HashMap<(u32, u64), B>,
}

impl CellSource for Store {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        self.m.get(&(oracle, idx)).copied().unwrap_or(B::from(0u64))
    }
}

impl Store {
    fn root6(&self) -> [u8; 32] {
        let mut e: Vec<(u64, u64)> =
            self.m.iter().filter(|(k, v)| k.0 == 6 && !v.is_zero()).map(|(k, v)| (k.1, canon(*v))).collect();
        e.sort();
        let mut h = blake3::Hasher::new();
        for (i, v) in e {
            h.update(&i.to_le_bytes());
            h.update(&v.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

#[derive(Clone)]
struct Data {
    insts: Vec<Inst>,
    lay: MscLayout,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Honest order; the claimed sum may be false.
    Plain,
    /// `mu_t` fitted after `eps` (needs the `late_mu_t` order).
    LateMuT,
    /// Masks swapped after `eps`, root committed before (shipped order).
    Swap,
    /// Masks swapped after `eps`, root absorbed after `eps` (`late_root6`).
    LateRoot,
}

#[derive(Clone, Copy)]
struct Mode {
    kind: Kind,
    /// Claimed sum of instance 0 = true sum + delta.
    delta: C,
    /// The chain of instance 0 runs on `w_alt`.
    wrong_w: bool,
    /// The closing claim of instance 0 leaves out the weight term.
    drop_w_term: bool,
}

fn honest() -> Mode {
    Mode { kind: Kind::Plain, delta: C::zero(), wrong_w: false, drop_w_term: false }
}

fn w_of(i: usize, d: &Inst, m: &Mode) -> Vec<B> {
    if i == 0 && m.wrong_w { d.w_alt.clone() } else { d.w.clone() }
}

fn base_store(d: &Data) -> Store {
    let mut s = Store::default();
    for it in &d.insts {
        for (x, &v) in it.w.iter().enumerate() {
            s.m.insert((5, it.w_off + x as u64), v);
        }
    }
    for x in 0..16u64 {
        s.m.insert((5, 16 + x), rnd(77, x));
        s.m.insert((7, 40 + x), rnd(78, x));
    }
    s
}

fn put_cells(s: &mut Store, lay: &MscLayout, it: &Inst) {
    for (j, c) in it.cells.iter().enumerate() {
        for (i, &v) in c.iter().enumerate() {
            s.m.insert((6, lay.base() + BLOCK_CELLS * (it.first + j as u64) + i as u64), v);
        }
    }
}

#[derive(Clone)]
struct Stmt {
    lay: MscLayout,
    /// (first round, k, claimed mu, weight offset)
    insts: Vec<(u64, usize, C, u64)>,
    extra: Vec<LinClaim<C>>,
    private: bool,
    weights: Vec<(u64, u64)>,
}

#[derive(Clone)]
struct Proof {
    root6: [u8; 32],
    inst: Vec<MscProof<C>>,
    lin: Vec<LinClaim<C>>,
    singles: Vec<SingleClaim<C>>,
    store: Store,
}

fn claimed(d: &Data, m: &Mode) -> Vec<C> {
    d.insts
        .iter()
        .enumerate()
        .map(|(i, it)| sum_g(&it.a, &w_of(i, it, m)) + if i == 0 { m.delta } else { C::zero() })
        .collect()
}

fn extra_claim(s: &Store, terms: Vec<LinTerm<C>>) -> LinClaim<C> {
    let value = terms.iter().fold(C::zero(), |a, t| a + eval_term(s, t).unwrap());
    LinClaim { terms, value }
}

fn xt(oracle: u32, offset: u64, log: u32, seed: u64, coef: u64) -> LinTerm<C> {
    LinTerm {
        oracle,
        offset,
        log_size: log,
        point: (0..log as u64).map(|i| rnd_e(seed, i)).collect(),
        coef: C::from_base(B::from(coef)),
    }
}

/// An honest extra producer claim (2 terms on oracle 5), canonical.
fn ok_extra(s: &Store) -> LinClaim<C> {
    extra_claim(s, vec![xt(5, 16, 4, 1, 1), xt(5, 16, 4, 2, 5)]).canonical()
}

fn stmt_of(d: &Data, m: &Mode, extra: Vec<LinClaim<C>>) -> Stmt {
    let mu = claimed(d, m);
    Stmt {
        lay: d.lay,
        insts: d.insts.iter().zip(&mu).map(|(it, &u)| (it.first, it.k, u, it.w_off)).collect(),
        extra,
        private: false,
        weights: d.insts.iter().map(|it| (it.w_off, it.w_off + (1u64 << it.k))).collect(),
    }
}

/// The toy prover. Reads the verifier-mutant flags for the order only.
fn prove(d0: &Data, m: Mode, extra: &[LinClaim<C>]) -> Proof {
    prove_on(d0, m, extra, &mut chain())
}

pub(super) fn prove_on<F: FsChain>(d0: &Data, m: Mode, extra: &[LinClaim<C>], ch: &mut F) -> Proof {
    let mut d = d0.clone();
    let mut st = base_store(&d);
    for it in &d.insts {
        put_cells(&mut st, &d.lay, it);
    }
    let root0 = st.root6();
    let late_root = site::late_root6();
    if !late_root {
        ch.absorb(MSC_ROOT6, &root0);
    }
    let mut late_root_val: Option<[u8; 32]> = None;
    let mut lin = Vec::new();
    let mut ps = Vec::new();
    for i in 0..d.insts.len() {
        let wv = w_of(i, &d.insts[i], &m);
        let k = d.insts[i].k;
        let mu_claim = sum_g(&d.insts[i].a, &wv) + if i == 0 { m.delta } else { C::zero() };
        let kind = if i == 0 { m.kind } else { Kind::Plain };
        let delta = if i == 0 { m.delta } else { C::zero() };
        let mut effs: Vec<[C; 3]> = d.insts[i].cells.iter().map(eff).collect();
        let mu_t;
        let eps;
        match kind {
            Kind::Plain => {
                mu_t = sum_mask(&effs);
                absorb_ext(ch, MSC_MU_T, &[mu_t]);
                eps = C::challenge(ch, MSC_EPS);
            }
            Kind::LateMuT => {
                eps = C::challenge(ch, MSC_EPS);
                mu_t = sum_mask(&effs) - eps * delta;
                absorb_ext(ch, MSC_MU_T, &[mu_t]);
            }
            Kind::Swap | Kind::LateRoot => {
                mu_t = sum_mask(&effs);
                absorb_ext(ch, MSC_MU_T, &[mu_t]);
                eps = C::challenge(ch, MSC_EPS);
                let shift = eps * delta * pow2(k).inverse().unwrap();
                effs[0][0] += shift;
                for (t, c) in shift.coords().into_iter().enumerate() {
                    d.insts[i].cells[0][4 * t] += c;
                }
                if kind == Kind::LateRoot {
                    let mut s2 = Store::default();
                    put_cells(&mut s2, &d.lay, &d.insts[i]);
                    let r = s2.root6();
                    ch.absorb(MSC_ROOT6, &r);
                    late_root_val = Some(r);
                }
            }
        }
        if late_root && i != 0 {
            unreachable!("late-root forgeries use 1 instance");
        }
        if late_root && kind == Kind::Plain {
            ch.absorb(MSC_ROOT6, &root0);
            late_root_val = Some(root0);
        }
        // the rounds
        let (mut aa, mut ww): (Vec<C>, Vec<C>) =
            (d.insts[i].a.iter().map(|&x| C::from_base(x)).collect(), wv.iter().map(|&x| C::from_base(x)).collect());
        let mut sprev = C::zero();
        let mut rounds = Vec::new();
        let mut g = Vec::new();
        let mut v = C::zero();
        for j in 0..k {
            let half = aa.len() / 2;
            let tail: C = (j + 1..k).fold(C::zero(), |s, q| s + ev(&effs[q], C::zero()) + ev(&effs[q], C::one()));
            let mut h = Vec::new();
            for t in 0..3u64 {
                let tt = C::from_base(B::from(t));
                let mut gt = C::zero();
                for p in 0..half {
                    let x = aa[2 * p] + tt * (aa[2 * p + 1] - aa[2 * p]);
                    let y = ww[2 * p] + tt * (ww[2 * p + 1] - ww[2 * p]);
                    gt += x * y;
                }
                let mut hv = eps * gt + pow2(k - j - 1) * (sprev + ev(&effs[j], tt));
                if k - j >= 2 {
                    hv += pow2(k - j - 2) * tail;
                }
                h.push(hv);
            }
            let msg = vec![h[0], h[2]];
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            v = interp_at(&h, r).unwrap();
            sprev += ev(&effs[j], r);
            aa = (0..half).map(|p| aa[2 * p] + r * (aa[2 * p + 1] - aa[2 * p])).collect();
            ww = (0..half).map(|p| ww[2 * p] + r * (ww[2 * p + 1] - ww[2 * p])).collect();
            rounds.push(msg);
            g.push(r);
        }
        let c = aa[0];
        let wfin = ww[0];
        absorb_ext(ch, SC_FINALS, &[c]);
        let _ = mu_claim;
        let mut terms = Vec::new();
        let mut value = v;
        if m.drop_w_term && i == 0 {
            value = v - eps * c * wfin;
        } else {
            terms.push(LinTerm { oracle: 5, offset: d.insts[i].w_off, log_size: k as u32, point: g.clone(), coef: eps * c });
        }
        for (j, gj) in g.iter().enumerate() {
            terms.extend(block_terms(*gj, mask_cell(&d.lay, d.insts[i].first, j as u64, 0, 0)).unwrap());
        }
        lin.push(LinClaim { terms, value }.canonical());
        ps.push(MscProof { mu_t, rounds, c });
    }
    lin.extend(extra.iter().cloned());
    lin.sort_by_key(|c| c.encode());
    let mut store = base_store(&d);
    for it in &d.insts {
        put_cells(&mut store, &d.lay, it);
    }
    Proof { root6: late_root_val.unwrap_or(root0), inst: ps, lin, singles: Vec::new(), store }
}

/// The verifier of the toy `O_end`: the MSC glue plus the linear claim side.
fn verify(s: &Stmt, p: &Proof) -> Result<(), Option<Site>> {
    verify_on(s, p, &mut chain())
}

pub(super) fn verify_on<F: FsChain>(s: &Stmt, p: &Proof, ch: &mut F) -> Result<(), Option<Site>> {
    clear_reject();
    let mut run = || -> Option<()> {
        let mut ctx = MscCtx::begin(ch, p.root6, s.lay);
        let mut derived = Vec::new();
        if p.inst.len() != s.insts.len() {
            return reject(Site::ProofShape);
        }
        for (i, (first, k, mu, w_off)) in s.insts.iter().enumerate() {
            let place = |g: &[C]| g.to_vec();
            let sp = MscSpec { first_round: *first, k: *k, mu: *mu, w_offset: *w_off, w_log: *k as u32, w_point: &place };
            derived.push(verify_instance(&mut ctx, &sp, &p.inst[i])?);
        }
        derived.extend(s.extra.iter().cloned());
        check_forms(&p.lin)?;
        check_clear(&p.singles, &s.weights, s.private)?;
        check_matches(&p.lin, &derived)?;
        check_base_open(&p.root6, &p.store.root6())?;
        check_rows(&p.store, &p.lin)
    };
    run().ok_or_else(last_reject)
}

fn two(junk: bool) -> Data {
    two_at(lay(), junk)
}

fn two_at(l: MscLayout, junk: bool) -> Data {
    Data { insts: vec![mk_inst(10, 3, 0, 0, junk), mk_inst(20, 2, 3, 8, junk)], lay: l }
}

fn one(first: u64) -> Data {
    Data { insts: vec![mk_inst(30, 3, first, 0, false)], lay: lay() }
}

/// Run `f` with the mutant flags cleared at the end.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_late_mu_t(false);
        set_late_root6(false);
        set_v141_point(false);
    }
}

fn lie() -> C {
    rnd_e(99, 1)
}

// ---------------------------------------------------------------- tests

#[test]
fn honest_twin_two_instances_with_running_block_offsets_accepts() {
    let d = two(false);
    let st = base_store(&d);
    let ex = vec![ok_extra(&st)];
    let m = honest();
    let p = prove(&d, m, &ex);
    assert_eq!(verify(&stmt_of(&d, &m, ex), &p), Ok(()));
    let first_cells: Vec<u64> = (0..2).map(|j| mask_cell(&lay(), 0, j, 0, 0)).collect();
    assert_eq!(first_cells, vec![8_912_896, 8_912_896 + 16]);
    assert_eq!(mask_cell(&lay(), 3, 0, 0, 0), 8_912_896 + 48, "instance 1 starts at the running sum");
}

#[test]
fn f_msc3_i_junk_in_position_2_and_t3_cells_still_accepts() {
    let d = two(true);
    let st = base_store(&d);
    let ex = vec![ok_extra(&st)];
    let m = honest();
    let p = prove(&d, m, &ex);
    assert_eq!(verify(&stmt_of(&d, &m, ex), &p), Ok(()));
    // the junk is real: the effective mask differs from the clean one
    let clean = two(false);
    assert_ne!(eff(&d.insts[0].cells[0]), eff(&clean.insts[0].cells[0]));
}

#[test]
fn f_msc3_ii_the_v141_point_mutant_refuses_an_honest_proof_at_lin_match() {
    let _r = Reset;
    let d = two(false);
    let m = honest();
    let p = prove(&d, m, &[]);
    let s = stmt_of(&d, &m, vec![]);
    assert_eq!(verify(&s, &p), Ok(()));
    set_v141_point(true);
    assert_eq!(verify(&s, &p), Err(Some(Site::LinMatch)));
}

#[test]
fn false_claim_is_refused_at_the_closing_claim_and_the_kill_accepts() {
    let d = one(0);
    let m = Mode { delta: lie(), ..honest() };
    let p = prove(&d, m, &[]);
    let s = stmt_of(&d, &m, vec![]);
    // form (b) has no round-sum check: the verifier's s(1) comes from the
    // false claim, so its closing claim differs from the prover's
    assert_eq!(verify(&s, &p), Err(Some(Site::LinMatch)));
    let _k = mutate(Site::LinMatch);
    assert_eq!(verify(&s, &p), Ok(()), "kill LinMatch: the false sum is accepted");
}

#[test]
fn f_msc1_late_mu_t_prover_accepts_on_the_mutant_and_refuses_when_shipped() {
    let _r = Reset;
    let d = one(0);
    let m = Mode { kind: Kind::LateMuT, delta: lie(), ..honest() };
    let s = stmt_of(&d, &m, vec![]);
    set_late_mu_t(true);
    let p = prove(&d, m, &[]);
    assert_eq!(verify(&s, &p), Ok(()), "mutant order: the false sum is accepted");
    set_late_mu_t(false);
    assert_eq!(verify(&s, &p), Err(Some(Site::LinMatch)), "shipped order refuses at the closing claim");
    // the shipped chain also refuses the same attack with the shipped order
    let p2 = prove(&d, Mode { kind: Kind::Plain, ..m }, &[]);
    assert_eq!(verify(&s, &p2), Err(Some(Site::LinMatch)));
}

#[test]
fn f_msc2_swap_after_eps_refuses_at_the_base_open_and_the_kill_accepts() {
    let d = one(0);
    let m = Mode { kind: Kind::Swap, delta: lie(), ..honest() };
    let s = stmt_of(&d, &m, vec![]);
    let p = prove(&d, m, &[]);
    assert_eq!(verify(&s, &p), Err(Some(Site::MscBaseOpen)));
    let _k = mutate(Site::MscBaseOpen);
    assert_eq!(verify(&s, &p), Ok(()), "kill MscBaseOpen: the swapped masks are accepted");
}

#[test]
fn f_msc2_late_root_prover_accepts_on_the_mutant_and_refuses_when_shipped() {
    let _r = Reset;
    let d = one(0);
    let m = Mode { kind: Kind::LateRoot, delta: lie(), ..honest() };
    let s = stmt_of(&d, &m, vec![]);
    set_late_root6(true);
    let p = prove(&d, m, &[]);
    assert_eq!(verify(&s, &p), Ok(()), "root after eps: accepted");
    set_late_root6(false);
    assert_eq!(verify(&s, &p), Err(Some(Site::LinMatch)));
}

#[test]
fn a_chain_on_the_wrong_weights_is_refused_at_the_row_value_or_the_match() {
    let d = one(0);
    // full claim: the weight term reads the committed W
    let m = Mode { wrong_w: true, ..honest() };
    let s = stmt_of(&d, &m, vec![]);
    let p = prove(&d, m, &[]);
    assert_eq!(verify(&s, &p), Err(Some(Site::LinValue)));
    {
        let _k = mutate(Site::LinValue);
        assert_eq!(verify(&s, &p), Ok(()), "kill LinValue: accepted");
    }
    // weight term dropped, value refit: the derived list names it
    let m2 = Mode { wrong_w: true, drop_w_term: true, ..honest() };
    let p2 = prove(&d, m2, &[]);
    assert_eq!(verify(&s, &p2), Err(Some(Site::LinMatch)));
    let _k = mutate(Site::LinMatch);
    assert_eq!(verify(&s, &p2), Ok(()), "kill LinMatch: the false weights are accepted");
}

#[test]
fn a_block_beyond_the_msc_slot_is_refused_and_the_kill_accepts() {
    let d = one(16383);
    let m = honest();
    let s = stmt_of(&d, &m, vec![]);
    let p = prove(&d, m, &[]);
    assert_eq!(verify(&s, &p), Err(Some(Site::MscSlot)));
    let _k = mutate(Site::MscSlot);
    assert_eq!(verify(&s, &p), Ok(()));
    // the last legal first round for k = 3 accepts
    let d2 = one(16384 - 3);
    let s2 = stmt_of(&d2, &m, vec![]);
    assert_eq!(verify(&s2, &prove(&d2, m, &[])), Ok(()));
}

fn extra_case(terms: Vec<LinTerm<C>>, canon_it: bool, site: Site) {
    let d = one(0);
    let st = base_store(&d);
    let mut c = extra_claim(&st, terms);
    if canon_it {
        c = c.canonical();
    }
    let m = honest();
    let s = stmt_of(&d, &m, vec![c.clone()]);
    let p = prove(&d, m, &[c]);
    assert_eq!(verify(&s, &p), Err(Some(site)), "{site:?}");
    let _k = mutate(site);
    assert_eq!(verify(&s, &p), Ok(()), "kill {site:?}");
}

#[test]
fn a_linear_claim_with_1_term_is_refused() {
    extra_case(vec![xt(5, 16, 4, 1, 1)], true, Site::LinFewTerms);
}

#[test]
fn a_linear_claim_with_a_repeated_term_is_refused() {
    extra_case(vec![xt(5, 16, 4, 1, 1), xt(5, 16, 4, 1, 2)], true, Site::LinRepeat);
}

#[test]
fn a_linear_claim_term_on_the_mask_is_refused() {
    extra_case(vec![xt(5, 16, 4, 1, 1), xt(7, 40, 4, 2, 1)], true, Site::LinOnMask);
}

#[test]
fn terms_out_of_canonical_order_are_refused() {
    let t = vec![xt(5, 16, 4, 1, 1), xt(5, 16, 4, 2, 5)];
    let mut sorted = t.clone();
    sorted.sort_by_key(|x| x.encode());
    sorted.reverse();
    extra_case(sorted, false, Site::LinOrder);
}

#[test]
fn claims_out_of_canonical_order_are_refused() {
    let d = two(false);
    let st = base_store(&d);
    let ex = vec![ok_extra(&st)];
    let m = honest();
    let s = stmt_of(&d, &m, ex.clone());
    let mut p = prove(&d, m, &ex);
    assert_eq!(verify(&s, &p), Ok(()));
    p.lin.reverse();
    assert_eq!(verify(&s, &p), Err(Some(Site::LinOrder)));
    let _k = mutate(Site::LinOrder);
    assert_eq!(verify(&s, &p), Ok(()));
}

#[test]
fn a_single_claim_on_a_weight_slot_is_refused_under_private_weights() {
    let d = one(0);
    let m = honest();
    let mut s = stmt_of(&d, &m, vec![]);
    s.private = true;
    let p0 = prove(&d, m, &[]);
    let single = |off: u64| SingleClaim { oracle: 5, offset: off, log_size: 3, point: vec![C::one(); 3], value: C::zero() };
    // honest twin: a single on a non-weight slot
    let mut ok = p0.clone();
    ok.singles.push(single(16));
    assert_eq!(verify(&s, &ok), Ok(()));
    // the same single on the weight slot, in an open statement
    let mut bad = p0.clone();
    bad.singles.push(single(0));
    let mut open = s.clone();
    open.private = false;
    assert_eq!(verify(&open, &bad), Ok(()));
    assert_eq!(verify(&s, &bad), Err(Some(Site::LinInClear)));
    let _k = mutate(Site::LinInClear);
    assert_eq!(verify(&s, &bad), Ok(()));
}

#[test]
fn every_new_site_is_named_in_the_all_list() {
    for s in [
        Site::MscSlot,
        Site::MscBaseOpen,
        Site::LinFewTerms,
        Site::LinRepeat,
        Site::LinOnMask,
        Site::LinInClear,
        Site::LinOrder,
        Site::LinMatch,
        Site::LinValue,
    ] {
        assert!(site::ALL.contains(&s));
    }
}

#[test]
fn a_claim_on_the_pad_slot_is_refused_and_the_kill_accepts() {
    let _r = Reset;
    // oracle 5, 2^20 cells, m = 4 rows, mode 7 (P = 512): slot [2^20 - 2048, 2^20)
    let (lo, hi) = pad_slot(20, 4, 512).unwrap();
    assert_eq!((lo, hi), ((1 << 20) - 2048, 1 << 20));
    let pads = [(ORACLE_MODEL, lo, hi)];
    // honest edges: a slot ending at lo, a slot on another oracle, a slot above
    assert_eq!(check_pad_slot(&[(ORACLE_MODEL, lo - 16, 4)], &pads), Some(()));
    assert_eq!(check_pad_slot(&[(ORACLE_BOUNDARY, lo, 4)], &pads), Some(()));
    assert_eq!(check_pad_slot(&[(ORACLE_MODEL, 0, 10)], &pads), Some(()));
    let bad = [
        ("slot overlaps the first pad cell", (ORACLE_MODEL, lo - 8, 4)),
        ("slot inside the pad slot", (ORACLE_MODEL, lo + 64, 5)),
        ("slot over the last pad cell", (ORACLE_MODEL, hi - 1, 0)),
    ];
    for (name, t) in bad {
        clear_reject();
        let got = check_pad_slot(&[t], &pads);
        println!("FORGERY msc pad {name} (k = 3): REJECTED at Some({:?}) (expected: PadSlot)", last_reject().unwrap());
        assert!(got.is_none(), "{name}");
        assert_eq!(last_reject(), Some(Site::PadSlot), "{name}");
        let _k = mutate(Site::PadSlot);
        println!("KILL msc pad {name} (k = 3), PadSlot off: ACCEPT");
        assert_eq!(check_pad_slot(&[t], &pads), Some(()), "{name}: kill");
    }
    assert!(pad_slot(20, 4096, 512).is_none(), "a slot larger than the commitment");
}

// ------------------------------------------------ KAT-MSC2 (RPCS s10)

const KAT2: &str = include_str!("kat_msc2_v1.txt");

fn kv<'a>(line: &'a str, key: &str) -> &'a str {
    let k = format!("{key}=");
    let at = line.find(&k).unwrap_or_else(|| panic!("no {key} in {line}")) + k.len();
    line[at..].split(' ').next().unwrap()
}

fn digest_hex(d: [u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Replays the KAT-MSC2 chains with D2's tags and frame code: init digest,
/// every event digest, every `eps` and every `mu_t` payload (minor 3 and 4).
#[test]
fn kat_msc2_tags_frames_and_digests_replay_byte_equal() {
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, MSC_ROOT6};
    let mut events = 0;
    let mut ch: Option<Blake3Chain> = None;
    for l in KAT2.lines() {
        if l.starts_with("CHAIN ") {
            let minor: u32 = kv(l, "minor").parse().unwrap();
            let fid = u32::from_str_radix(kv(l, "field_id").trim_start_matches("0x"), 16).unwrap();
            assert_eq!(fid, C::FIELD_ID);
            let c = Blake3Chain::with_minor(minor, kv(l, "label").as_bytes(), kv(l, "hiding").parse().unwrap(), fid, &[0u8; 32]);
            assert_eq!(digest_hex(c.digest()), kv(l, "init_digest"), "init minor {minor}");
            ch = Some(c);
        } else if l.starts_with("EVENT ") {
            let c = ch.as_mut().unwrap();
            let tag = kv(l, "tag");
            if l.contains(" ABSORB ") {
                let pl = hex_bytes(kv(l, "payload"));
                assert_eq!(pl.len(), kv(l, "payload_len").parse::<usize>().unwrap());
                if tag == "msc/root6" {
                    c.absorb(MSC_ROOT6, &pl);
                } else {
                    assert_eq!(tag, "msc/mu_t");
                    let mu = hex_e(kv(l, "mu_t"));
                    assert_eq!(ext_bytes(&[mu]), pl, "mu_t payload bytes");
                    absorb_ext(c, MSC_MU_T, &[mu]);
                }
            } else {
                assert_eq!(tag, "msc/eps");
                assert_eq!(C::challenge(c, MSC_EPS), hex_e(kv(l, "eps")), "eps");
            }
            assert_eq!(digest_hex(c.digest()), kv(l, "digest"), "digest after {l}");
            events += 1;
        }
    }
    assert_eq!(events, 10);
}

/// The real verifier path emits the KAT's first 3 events of chain minor 3
/// (root6, mu_t of instance 0, eps) in that order, then `sc/round`.
#[test]
fn verify_instance_emits_the_kat_msc2_event_order() {
    use crate::fasr_next::fs::RecordingChain;
    let l0 = KAT2.lines().find(|l| l.starts_with("CHAIN ") && kv(l, "minor") == "3").unwrap();
    let evs: Vec<&str> = KAT2
        .lines()
        .skip_while(|l| *l != l0)
        .skip(1)
        .take_while(|l| l.starts_with("EVENT "))
        .collect();
    let root = hex_bytes(kv(evs[0], "payload"));
    let mut root6 = [0u8; 32];
    root6.copy_from_slice(&root);
    let mu_t = hex_e(kv(evs[1], "mu_t"));
    let inner = Blake3Chain::with_minor(3, b"c2p-test", 1, C::FIELD_ID, &[0u8; 32]);
    let mut rc = RecordingChain::new(inner);
    let mut ctx = MscCtx::begin(&mut rc, root6, lay());
    let w_point = |g: &[C]| g.to_vec();
    let sp = MscSpec { first_round: 0, k: 1, mu: C::zero(), w_offset: 0, w_log: 1, w_point: &w_point };
    let pf = MscProof { mu_t, rounds: vec![vec![C::zero(); MASK_DEGREE]], c: C::zero() };
    clear_reject();
    let _ = verify_instance(&mut ctx, &sp, &pf);
    let tags: Vec<&[u8]> = rc.events.iter().take(4).map(|e| e.tag).collect();
    assert_eq!(tags, vec![&b"msc/root6"[..], b"msc/mu_t", b"msc/eps", b"sc/round"]);
    assert_eq!(rc.events[0].kind, 0xA5);
    assert_eq!(rc.events[0].bytes, root);
    assert_eq!(rc.events[1].bytes, hex_bytes(kv(evs[1], "payload")));
    assert_eq!(rc.events[2].kind, 0x5A);
}

// ------------------------------------------- the view of t (E-11)

fn tview_run(s: &Stmt, p: &Proof, t: &mut crate::transcript::Transcript) -> Result<(), Option<Site>> {
    verify_on(s, p, &mut crate::fasr_next::tview::TView::new(t))
}

#[test]
fn verify_instance_runs_on_the_view_of_t_and_refuses_a_forgery() {
    use crate::transcript::Transcript;
    let d = two(false);
    let st = base_store(&d);
    let ex = vec![ok_extra(&st)];
    let m = honest();
    let mut tp = Transcript::new(b"msc-view");
    let p = prove_on(&d, m, &ex, &mut crate::fasr_next::tview::TView::new(&mut tp));
    let s = stmt_of(&d, &m, ex);
    let mut tv = Transcript::new(b"msc-view");
    assert_eq!(tview_run(&s, &p, &mut tv), Ok(()));
    assert_eq!(tv.digest(), tp.digest(), "prover and verifier end on the same t state");
    // forged: the round messages differ, so a challenge differs
    let mut bad = p.clone();
    bad.inst[0].rounds[0][0] += C::one();
    let mut tv = Transcript::new(b"msc-view");
    assert!(tview_run(&s, &bad, &mut tv).is_err());
    // the same proof on a different t (other label) is refused
    let mut tw = Transcript::new(b"other");
    assert!(tview_run(&s, &p, &mut tw).is_err());
}

// ------------------------------- KAT v2 of the t-view events (ZKKAT, E-11)

#[cfg(feature = "field_k3")]
mod tview_kat {
    use super::*;
    use crate::fasr_next::fs::{Event, RecordingChain};
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, MSC_ROOT6, SC_FINALS};
    use crate::fasr_next::tview::TView;
    use crate::transcript::Transcript;

    const KAT: &str = crate::fasr_next::c2p_verify::v4::KAT_TVIEW_V2;

    fn tag_of(n: &str) -> crate::fasr_next::fs::Tag {
        match n {
            "msc/root6" => MSC_ROOT6,
            "msc/mu_t" => MSC_MU_T,
            "msc/eps" => MSC_EPS,
            "sc/round" => SC_ROUND,
            "sc/ch" => SC_CH,
            "sc/finals" => SC_FINALS,
            _ => panic!("tag {n}"),
        }
    }

    struct Ev {
        kind: String,
        tag: String,
        input: Vec<u8>,
        digest: String,
        challenge: Option<C>,
    }

    fn chains() -> Vec<(String, String, String, Vec<Ev>)> {
        let mut out: Vec<(String, String, String, Vec<Ev>)> = Vec::new();
        for l in KAT.lines() {
            if l.starts_with("CHAIN ") {
                out.push((kv(l, "label").into(), kv(l, "init_digest").into(), kv(l, "name").into(), Vec::new()));
            } else if l.starts_with("EVENT ") {
                let kind = l.split(' ').nth(3).unwrap().to_string();
                let tag = if kind == "RAW" { String::new() } else { kv(l, "tag").into() };
                let challenge = l.contains(" challenge=").then(|| hex_e(kv(l, "challenge")));
                out.last_mut().unwrap().3.push(Ev {
                    kind,
                    tag,
                    input: hex_bytes(kv(l, "input")),
                    digest: kv(l, "digest").into(),
                    challenge,
                });
            }
        }
        out
    }

    #[test]
    fn kat_v2_events_replay_on_the_view_byte_equal() {
        let cs = chains();
        assert_eq!(cs.len(), 3);
        let mut n = 0;
        for (label, init, name, evs) in &cs {
            assert_eq!(label.as_str(), "c2p-kat-c2-tview");
            let mut t = Transcript::new(b"c2p-kat-c2-tview");
            assert_eq!(digest_hex(t.digest()), *init, "{name} init");
            for e in evs {
                match e.kind.as_str() {
                    "RAW" => t.absorb_bytes(&e.input),
                    "ABSORB" => {
                        let hl = 2 + e.tag.len() + 8;
                        TView::new(&mut t).absorb(tag_of(&e.tag), &e.input[hl..]);
                    }
                    _ => {
                        let c = TView::new(&mut t).squeeze_coords(tag_of(&e.tag), 3);
                        assert_eq!(C::from_coords(&c).unwrap(), e.challenge.unwrap(), "{name} {}", e.tag);
                    }
                }
                assert_eq!(digest_hex(t.digest()), e.digest, "{name} digest after {}", e.tag);
                n += 1;
            }
        }
        assert_eq!(n, KAT.lines().filter(|l| l.starts_with("EVENT ")).count());
    }

    /// `verify_instance` on the view emits the KAT events of chain A_k2
    /// (and B_k4) byte for byte: it is the verifier path, not a replay.
    #[test]
    fn kat_v2_verify_instance_emits_the_kat_events() {
        for (label, _, name, evs) in chains().into_iter().filter(|c| c.2 != "C_k2_then_k4") {
            assert_eq!(label.as_str(), "c2p-kat-c2-tview");
            let mut t = Transcript::new(b"c2p-kat-c2-tview");
            t.absorb_bytes(&evs[0].input);
            let root = &evs[1].input[evs[1].input.len() - 32..];
            let mut root6 = [0u8; 32];
            root6.copy_from_slice(root);
            let body = &evs[2..];
            let payload = |e: &Ev| e.input[2 + e.tag.len() + 8..].to_vec();
            let e_at = |b: &[u8]| -> C {
                hex_e(&format!("({:x},{:x},{:x})", u64::from_le_bytes(b[0..8].try_into().unwrap()), u64::from_le_bytes(b[8..16].try_into().unwrap()), u64::from_le_bytes(b[16..24].try_into().unwrap())))
            };
            let mu_t = e_at(&payload(&body[0]));
            let rounds: Vec<Vec<C>> = body
                .iter()
                .filter(|e| e.tag == "sc/round")
                .map(|e| {
                    let p = payload(e);
                    vec![e_at(&p[..24]), e_at(&p[24..48])]
                })
                .collect();
            let c = e_at(&payload(body.last().unwrap()));
            let k = rounds.len();
            let mut rc = RecordingChain::new(TView::new(&mut t));
            let mut ctx = MscCtx::begin(&mut rc, root6, lay());
            let w_point = |g: &[C]| g.to_vec();
            let sp = MscSpec { first_round: 0, k, mu: C::zero(), w_offset: 0, w_log: k as u32, w_point: &w_point };
            clear_reject();
            assert!(verify_instance(&mut ctx, &sp, &MscProof { mu_t, rounds, c }).is_some(), "{name}");
            let got: Vec<&Event> = rc.events.iter().collect();
            let want = &evs[1..];
            assert_eq!(got.len(), want.len(), "{name} event count");
            for (g, w) in got.iter().zip(want) {
                assert_eq!(g.tag, tag_of(&w.tag).bytes(), "{name} order");
                if w.kind == "ABSORB" {
                    assert_eq!(g.bytes, w.input[2 + w.tag.len() + 8..], "{name} {}", w.tag);
                }
            }
            drop(rc);
            assert_eq!(digest_hex(t.digest()), evs.last().unwrap().digest, "{name} final digest");
        }
    }
}

// ------------------------------------------- both registered layouts (ZKV)

#[test]
fn the_msc_slot_base_follows_the_layout() {
    assert_eq!(lay().base(), 8_912_896);
    assert_eq!(lay128().base(), 786_432);
    assert_eq!(MscLayout::pe(128, 16).unwrap().base(), 786_432);
    assert_eq!(lay128().cells(), 1 << 18);
    clear_reject();
    assert!(MscLayout::pe(64, 1).is_none(), "no MSC slot at an unregistered layout");
    assert_eq!(last_reject(), Some(Site::MscSlot));
    clear_reject();
    assert!(MscLayout::pe(4096, 17).is_none());
    assert_eq!(last_reject(), Some(Site::MscSlot));
}

#[test]
fn form_b_honest_twin_accepts_and_a_forged_round_is_refused_at_both_layouts() {
    for l in [lay(), lay128()] {
        let d = two_at(l, false);
        let st = base_store(&d);
        let ex = vec![ok_extra(&st)];
        let m = honest();
        let p = prove(&d, m, &ex);
        let s = stmt_of(&d, &m, ex);
        assert_eq!(verify(&s, &p), Ok(()), "honest twin at base {}", l.base());
        // forged round message: s(0) + 1 (form (b) has no round-sum check, so
        // the verifier's closing claim differs from the prover's)
        let mut bad = p.clone();
        bad.inst[0].rounds[1][0] += C::one();
        assert_eq!(verify(&s, &bad), Err(Some(Site::LinMatch)), "base {}", l.base());
        let mut bad = p.clone();
        bad.inst[1].rounds[0][1] += C::one();
        assert_eq!(verify(&s, &bad), Err(Some(Site::LinMatch)), "base {}", l.base());
        // a form (a) message (3 values) is a shape error
        let mut bad = p.clone();
        bad.inst[0].rounds[0].push(C::one());
        assert_eq!(verify(&s, &bad), Err(Some(Site::ProofShape)));
    }
}

#[test]
fn a_proof_for_one_layout_is_refused_by_a_verifier_on_the_other() {
    let d = two_at(lay128(), false);
    let m = honest();
    let p = prove(&d, m, &[]);
    let s = stmt_of(&d, &m, vec![]);
    assert_eq!(verify(&s, &p), Ok(()));
    // the statement's layout is the verifier's: the 4096 base reads other cells
    let mut s4 = s.clone();
    s4.lay = lay();
    assert!(verify(&s4, &p).is_err(), "the wrong slot base is refused");
}

#[test]
fn the_msc_slot_end_follows_the_layout_size() {
    // the last legal first round for k = 3 in a 2^18-cell slot
    for l in [lay(), lay128()] {
        let mut d = one(16384 - 3);
        d.lay = l;
        let m = honest();
        let s = stmt_of(&d, &m, vec![]);
        assert_eq!(verify(&s, &prove(&d, m, &[])), Ok(()));
        let mut d = one(16384 - 2);
        d.lay = l;
        let s = stmt_of(&d, &m, vec![]);
        assert_eq!(verify(&s, &prove(&d, m, &[])), Err(Some(Site::MscSlot)));
    }
}

#[test]
fn the_order_guard_accepts_the_honest_msc_events_and_refuses_a_swapped_order() {
    use crate::fasr_next::order::{OrderGuard, OrderRules};
    use crate::fasr_next::tview::TView;
    use crate::transcript::Transcript;
    let d = one(0);
    let m = honest();
    let mut tp = Transcript::new(b"msc-guard");
    let p = prove_on(&d, m, &[], &mut TView::new(&mut tp));
    let s = stmt_of(&d, &m, vec![]);
    let rules = OrderRules { msc: true, ..Default::default() };
    let mut tv = Transcript::new(b"msc-guard");
    let mut view = TView::new(&mut tv);
    let mut g = OrderGuard::new(&mut view, rules.clone());
    assert_eq!(verify_on(&s, &p, &mut g), Ok(()));
    assert_eq!(g.fault(), None, "honest order");
    // the late-mu_t order (eps before mu_t): the guard refuses it
    let _r = Reset;
    set_late_mu_t(true);
    let mut tv = Transcript::new(b"msc-guard");
    let mut view = TView::new(&mut tv);
    let mut g = OrderGuard::new(&mut view, rules);
    let _ = verify_on(&s, &p, &mut g);
    assert_eq!(g.fault(), Some(&b"msc/eps"[..]));
}

// block_terms with its constants made once, and LinClaim::canonical, against the first forms.
#[cfg(test)]
mod block_consts_tests {

    use super::*;
    use crate::fasr_next::field::gl3::Gl3;
    use crate::fasr_next::site::{clear_reject, last_reject, set_v141_point};
    use ark_ff::{Field, One, Zero};

    type C = Gl3;

    fn xs(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn base(v: u64) -> C {
        C::from_base(B::from(v))
    }

    /// The body of `block_terms` before the constants were made once.
    fn old_block_terms(g: C, offset: u64) -> Option<Vec<LinTerm<C>>> {
        if C::DEGREE != 3 {
            return reject(Site::ProofShape);
        }
        let one = C::one();
        let x = C::basis(1);
        let x2 = x * x;
        let z1 = x * (one + x).inverse()?;
        let z2 = x2 * (one + x2).inverse()?;
        let tail = (one + x) * (one + x2);
        let mk = |p0: C, p1: C, coef: C| LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset,
            log_size: 4,
            point: vec![p0, p1, z1, z2],
            coef,
        };
        let mut v = if site::v141_point() {
            let zg = g * (one + g).inverse()?;
            let zg2 = g * g * (one + g * g).inverse()?;
            vec![mk(zg, zg2, (one + g) * (one + g * g) * tail)]
        } else if (one + g).is_zero() {
            let mut v = Vec::new();
            for b0 in 0..2u32 {
                for b1 in 0..2u32 {
                    let pw = (0..b0 + b1).fold(one, |a, _| a * g);
                    v.push(mk(C::from_base(B::from(b0 as u64)), C::from_base(B::from(b1 as u64)), pw * tail));
                }
            }
            v
        } else {
            let zg = g * (one + g).inverse()?;
            vec![mk(zg, zg, (one + g) * (one + g) * tail)]
        };
        v.sort_by_key(|t| t.encode());
        Some(v)
    }

    /// Random points and the exceptional ones: `1 + g = 0`, `1 + g^2 = 0` (g = sqrt(-1) =
    /// 2^48 in the base field), `g = 0`, `g = 1`, the basis elements, `g^2 = X`.
    fn points() -> Vec<C> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut v: Vec<C> = (0..300).map(|_| C::from_coords(&[B::from(xs(&mut s)), B::from(xs(&mut s)), B::from(xs(&mut s))]).unwrap()).collect();
        let minus_one = -C::one();
        let i4 = base(1u64 << 48);
        v.extend([C::zero(), C::one(), minus_one, i4, -i4, C::basis(1), C::basis(2), base(2), base(1 << 24), -base(1 << 24)]);
        v
    }

    #[test]
    fn the_exceptional_points_are_there() {
        let one = C::one();
        assert!(points().iter().any(|g| (one + *g).is_zero()), "1 + g = 0");
        assert!(points().iter().any(|g| (one + *g * *g).is_zero()), "1 + g^2 = 0");
        assert!(points().iter().any(|g| g.is_zero()));
    }

    #[test]
    fn block_terms_equal_the_first_form_at_every_point_in_both_modes() {
        let (mut some, mut none) = (0, 0);
        for flag in [false, true] {
            set_v141_point(flag);
            let kc = block_consts::<C>().unwrap();
            for (i, g) in points().into_iter().enumerate() {
                let off = 16 * i as u64;
                clear_reject();
                let want = old_block_terms(g, off);
                let w_site = last_reject();
                clear_reject();
                let got = block_terms(g, off);
                assert_eq!(got, want, "block_terms flag {flag} g {g:?}");
                assert_eq!(last_reject(), w_site, "refusal site flag {flag} g {g:?}");
                assert_eq!(block_terms_with(&kc, g, off), want, "block_terms_with flag {flag} g {g:?}");
                some += usize::from(want.is_some());
                none += usize::from(want.is_none());
            }
        }
        set_v141_point(false);
        // the refusals ran too: the mutant form refuses 1 + g = 0 (g = -1) and 1 + g^2 = 0 (g = 2^48 and -2^48)
        assert!(some > 500 && none == 3, "some {some} none {none}");
    }

    #[test]
    fn a_changed_constant_or_point_is_seen_by_the_comparison() {
        // control: the comparison fails for a wrong term
        let g = base(5);
        let mut bad = block_terms(g, 0).unwrap();
        bad[0].coef += C::one();
        assert_ne!(Some(bad), old_block_terms(g, 0));
        let mut bad = block_terms(g, 0).unwrap();
        bad[0].point[2] += C::one();
        assert_ne!(Some(bad), old_block_terms(g, 0));
        let mut bad = block_terms(g, 0).unwrap();
        bad[0].point[0] += C::one();
        assert_ne!(Some(bad), old_block_terms(g, 0));
    }

    #[test]
    fn a_field_of_degree_other_than_3_is_refused_at_the_same_site() {
        use crate::goldilocks::Goldilocks2;
        clear_reject();
        assert!(block_consts::<Goldilocks2>().is_none());
        assert_eq!(last_reject(), Some(Site::ProofShape));
        clear_reject();
        assert!(block_terms(Goldilocks2::one(), 0).is_none());
        assert_eq!(last_reject(), Some(Site::ProofShape));
    }

    /// `LinClaim::canonical` sorts by the encoded bytes with 1 encoding per term
    /// (`sort_by_cached_key`): the order of `sort_by_key`, on lists with duplicates,
    /// equal prefixes (same oracle, offset and point, other coefficient) and every length.
    #[test]
    fn canonical_sorts_as_sort_by_key_does() {
        let mut s = 0x5851_F42D_4C95_7F2Du64;
        let mut n_sorted = 0;
        for n in [0usize, 1, 2, 3, 5, 8, 17, 64, 200] {
            for case in 0..10 {
                let pool: Vec<LinTerm<C>> = (0..(n / 2 + 1))
                    .map(|_| LinTerm {
                        oracle: (xs(&mut s) % 3) as u32,
                        offset: xs(&mut s) % 40,
                        log_size: (xs(&mut s) % 4) as u32,
                        point: (0..(xs(&mut s) % 3)).map(|_| base(xs(&mut s) % 5)).collect(),
                        coef: base(xs(&mut s) % 3),
                    })
                    .collect();
                let terms: Vec<LinTerm<C>> = (0..n).map(|i| {
                    let mut t = pool[(xs(&mut s) as usize) % pool.len()].clone();
                    if case % 2 == 1 && i % 3 == 0 {
                        t.coef = base(xs(&mut s) % 7); // same key prefix, other coefficient
                    }
                    t
                }).collect();
                let lc = LinClaim { terms: terms.clone(), value: base(case as u64) };
                let mut want = terms;
                want.sort_by_key(|t| t.encode());
                assert_eq!(lc.canonical().terms, want, "n {n} case {case}");
                assert_eq!(lc.canonical().value, lc.value);
                n_sorted += lc.terms.len();
            }
        }
        assert!(n_sorted > 1000, "{n_sorted}");
        // control: an unsorted list is changed by canonical
        let a = LinTerm { oracle: 2, offset: 0, log_size: 0, point: vec![], coef: base(1) };
        let b = LinTerm { oracle: 1, offset: 0, log_size: 0, point: vec![], coef: base(1) };
        let lc = LinClaim { terms: vec![a.clone(), b.clone()], value: base(0) };
        assert_eq!(lc.canonical().terms, vec![b, a]);
    }
}
