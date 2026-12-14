//! Form B1 at `mlp.h`, statement version 4 (spec v1.4.4 11.3 (e)), on the
//! composed 1-layer verifier (`LayerV` through `run_full`: the C6 claim on
//! `w` meets its producer at once). Honest columns, cast columns and the
//! whole `mlp.h` DS (the cast terms and the 11 B1 terms) come from D1's
//! reference (`cast_exact_ref::{b1, mlph}`), a separate author; this file
//! plants a forgery by editing D1's columns. Only the cast columns of a
//! forgery with no fiber (`cc_generic`) are the verifier author's code:
//! they are checked equal to D1's on the honest layers.
//!
//! Every row asserts its site, has a kill (the site or the term off) and an
//! honest twin. B1 needs `RT = 24` (the limb trees are 24, 24 and 14 bits),
//! so a run builds the 2^25-entry range table: run on a box, release build.

use super::*;
use ark_ff::{One, Zero};
use crate::cast_exact_ref::{CastSpec, b1 as d1, mlph as d1m};
use crate::fasr_next::field::{gl3::Gl3, lift_centred};
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::site::set_b1_term_off;

const NC: usize = 3;
const NB: usize = 2;
const NV: u32 = 5;
const H_AN: u32 = 37;
const PM1: u64 = 0xFFFF_FFFF_0000_0000;

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_b1_term_off(0);
        crate::fasr_next::site::set_a_cap(0);
    }
}

pub(super) fn verdict(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(s) => format!("REJECTED at {s:?}"),
    }
}

/// The integer tensor `W` at `h_an`: block `b` has its maximum `400 2^f_b`
/// (`opf` = `f_b`), signed by `neg[b]`, 2 equal-maximum cells (cells 0 and
/// 1) and small cells after.
fn wi_of(fb: &[u32], neg: &[bool]) -> Vec<i128> {
    wi_top(fb, neg, |f| 400i128 << f)
}

/// [`wi_of`] with the block maximum `top(f_b)`.
fn wi_top(fb: &[u32], neg: &[bool], top: fn(u32) -> i128) -> Vec<i128> {
    let mut v = vec![0i128; fb.len() << NC];
    for (b, (&f, &n)) in fb.iter().zip(neg).enumerate() {
        let m = top(f);
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

fn inst_for(f_lo: u32, f: u32) -> CastInst {
    CastInst::mlp_h_v4(0, NV, H_AN, f_lo, f, MlpH::for_b1(H_AN, NC as u32, f_lo, f).unwrap())
}

fn stmt_for(inst: CastInst) -> LayerStmt {
    LayerStmt {
        layer: 3,
        rt: range::RT,
        policy: 0,
        casts: vec![inst],
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: 4,
    }
}

/// Cast columns from the verifier author's table rows: for a witness with
/// no fiber (`g` wraps in the field). Committed limbs are the 24-bit chunks.
fn cc_generic(inst: &CastInst, wi: &[i128], idx: &[usize]) -> d1m::CastCols {
    let r = inst.table.r_bits;
    let k = (r as usize).div_ceil(24);
    let n = wi.len();
    let (mut lo, mut hi) = (vec![0i64; n], vec![0i64; n]);
    let (mut g1, mut g2) = (vec![0u64; n], vec![0u64; n]);
    let mut ell = vec![vec![0u64; n]; 2 * k];
    for x in 0..n {
        let row = inst.table.rows[idx[x]];
        (lo[x], hi[x]) = (row.lo, row.hi);
        g1[x] = canon(embed_i128(wi[x] - row.lo as i128));
        g2[x] = canon(embed_i128(row.hi as i128 - wi[x]));
        for (leg, g) in [(0usize, g1[x]), (1, g2[x])] {
            for i in 0..k - 1 {
                ell[leg * k + i][x] = (g >> (24 * i)) & 0xFF_FFFF;
            }
        }
    }
    d1m::CastCols { n_h: NC + NB, r, k, lo, hi, g1, g2, ell }
}

/// A layer with its D1 witness, ready to run.
#[derive(Clone)]
pub(super) struct Forged {
    pub(super) st: LayerStmt,
    pub(super) w: Vec<CastWitness>,
    pub(super) sim: B1Sim,
}

/// From D1's honest witness `wit` (columns possibly edited by the test) and
/// the public `(f_lo, f)`; `idx` the table row of each cell.
fn forged(wit: &d1::B1Wit, f_lo: u32, f: u32, idx: &[usize]) -> Forged {
    let inst = stmt_for(inst_for(f_lo, f));
    let cc = cc_generic(&inst.casts[0], &wit.wi, idx);
    let w = CastWitness {
        w: wit.wi.iter().map(|&x| embed_i128(x)).collect(),
        codes: idx.to_vec(),
        leg_codes: None,
    };
    let mut cols = wit.cols.clone();
    (cols.f, cols.f_lo) = (f, f_lo);
    Forged { st: inst, w: vec![w], sim: B1Sim { cols, cc } }
}

fn honest_wit(fb: &[u32], neg: &[bool]) -> d1::B1Wit {
    honest_wit_top(fb, neg, |f| 400i128 << f)
}

fn honest_wit_top(fb: &[u32], neg: &[bool], top: fn(u32) -> i128) -> d1::B1Wit {
    let wit = d1::build(CastSpec::OCP448, NC, &wi_top(fb, neg, top)).expect("honest B1 witness");
    assert_eq!(wit.fb, fb, "D1's block fracs");
    wit
}

/// The honest layer: D1's columns and D1's cast columns.
pub(super) fn honest(fb: &[u32], neg: &[bool]) -> Forged {
    honest_top(fb, neg, |f| 400i128 << f)
}

fn honest_top(fb: &[u32], neg: &[bool], top: fn(u32) -> i128) -> Forged {
    let wit = honest_wit_top(fb, neg, top);
    let idx: Vec<usize> = wit.idx.iter().map(|&i| i as usize).collect();
    let mut f = forged(&wit, wit.cols.f_lo, wit.cols.f, &idx);
    f.sim.cc = d1m::cast_cols(CastSpec::OCP448, &wit);
    f
}

pub(super) fn go<C: ChallengeField>(f: &Forged, tamper: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>) -> Result<(), Option<Site>> {
    set_b1_sim(Some(f.sim.clone()));
    run_full::<C>(&f.st, &f.w, &[], Cheat::default(), tamper).0
}

/// [`go`] split in 2: the prover of `f` runs once, each [`GoProved::go`] is
/// 1 verifier run on a copy of that proof (`FullProved::verify` says when
/// the proof may be reused and when the prover runs again).
pub(super) struct GoProved<'a, C: ChallengeField> {
    f: &'a Forged,
    p: FullProved<'a, C>,
}

pub(super) fn go_prove<'a, C: ChallengeField>(f: &'a Forged) -> GoProved<'a, C> {
    go_prove_c(f, Cheat::default())
}

/// [`go_prove`] for a prover with a [`Cheat`].
pub(super) fn go_prove_c<'a, C: ChallengeField>(f: &'a Forged, cheat: Cheat) -> GoProved<'a, C> {
    set_b1_sim(Some(f.sim.clone()));
    GoProved { f, p: run_full_prove::<C>(&f.st, &f.w, &[], cheat) }
}

impl<C: ChallengeField> GoProved<'_, C> {
    pub(super) fn go(&mut self, tamper: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>) -> Result<(), Option<Site>> {
        set_b1_sim(Some(self.f.sim.clone()));
        self.p.verify(tamper).0
    }
}

thread_local! {
    /// The one row a split test runs on this thread, and the tags `want`
    /// was asked about, and the forgery rows run.
    static ONLY_ROW: std::cell::RefCell<Option<&'static str>> = const { std::cell::RefCell::new(None) };
    static ASKED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    static ROWS_RUN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rows to run: the row of the split test of this thread, else the `B1_ROWS`
/// list (comma separated), all when unset.
fn want(tag: &str) -> bool {
    if let Some(t) = ONLY_ROW.with(|r| *r.borrow()) {
        ASKED.with(|a| a.borrow_mut().push(tag.to_string()));
        return t == tag;
    }
    std::env::var("B1_ROWS").map_or(true, |v| v.split(',').any(|t| t == tag))
}

/// Run `body` with only row `tag`; every row the body asks about must be in
/// `all` (in order), and exactly 1 forgery row must run.
fn only_row(tag: &'static str, all: &[&str], body: impl FnOnce()) {
    ASKED.with(|a| a.borrow_mut().clear());
    ROWS_RUN.with(|c| c.set(0));
    ONLY_ROW.with(|r| *r.borrow_mut() = Some(tag));
    body();
    ONLY_ROW.with(|r| *r.borrow_mut() = None);
    let asked = ASKED.with(|a| a.borrow().clone());
    assert_eq!(asked, all, "the split tests name every row of the test they replace");
    assert_eq!(ROWS_RUN.with(|c| c.get()), 1, "row {tag} ran");
}

fn set_col(c: &mut [u64], i: usize, v: u64) {
    c[i] = v;
}

/// Limbs `(l0, l1, l2)` of the canonical residue of `leg` (a negative `leg`
/// wraps and makes `l2 >= 2^14`).
fn limbs3(leg: i128) -> [u64; 3] {
    let u = canon(embed_i128(leg));
    [u & 0xFF_FFFF, (u >> 24) & 0xFF_FFFF, u >> 48]
}

fn set_limbs(c: &mut d1::B1Cols, b: usize, leg: i128) {
    let l = limbs3(leg);
    (c.l0[b], c.l1[b], c.l2[b]) = (l[0], l[1], l[2]);
}

fn fld(x: i128) -> u64 {
    canon(embed_i128(x))
}

/// One forgery row: refused at `site`, then its kill (the term, or the site
/// when `term` is `None`, off): the layer accepts.
pub(super) fn row<C: ChallengeField>(name: &str, term: Option<u8>, site: Site, f: &Forged, ok: &mut bool) {
    let k = C::DEGREE;
    let tag = term.map_or(String::new(), |t| format!(" term T{t}"));
    // The kill reuses the proof unless its prover could differ (a B1 term off).
    let mut gp = go_prove::<C>(f);
    let r = gp.go(None);
    let hit = r == Err(Some(site));
    println!(
        "FORGERY b1{tag} {name} (k = {k}): {} (expected: {site:?}){}",
        verdict(&r),
        if hit { "" } else { " WRONG SITE" }
    );
    let kr = match term {
        Some(t) => {
            let _g = Reset;
            set_b1_term_off(t);
            gp.go(None)
        }
        None => {
            let _off = mutate(site);
            gp.go(None)
        }
    };
    let off = term.map_or(format!("{site:?} off"), |t| format!("{site:?} off (term T{t} only)"));
    let hitk = kr == Ok(());
    println!(
        "KILL b1{tag} {name} (k = {k}), {off}: {}{}",
        verdict(&kr),
        if hitk { "" } else { " UNEXPECTED" }
    );
    *ok &= hit && hitk;
}

fn row2(name: &str, term: Option<u8>, site: Site, f: &Forged, ok: &mut bool) {
    ROWS_RUN.with(|c| c.set(c.get() + 1));
    row::<Gl3>(name, term, site, f, ok);
    row::<E>(name, term, site, f, ok);
}

const B1_HONEST_FRAC_CASES: [(&str, [u32; 4]); 6] = [
    ("F_lo 10, F 12", [10u32, 12, 12, 11]),
    ("F_lo = F = 10", [10, 10, 10, 10]),
    ("F_lo 10, F 26 (spread 16, honest)", [10, 26, 12, 11]),
    ("F_lo 10, F 28 (spread 18, last accepted)", [10, 28, 12, 11]),
    ("F_lo = F = 53", [53, 53, 53, 53]),
    ("F_lo = F = 30", [30, 30, 30, 30]),
];

fn b1_honest_frac_pair(slice: &[(&str, [u32; 4])]) {
    let neg = [false, true, false, true];
    let mut fails = 0;
    for &(name, fb) in slice {
        let h = honest(&fb, &neg);
        for (k, r) in [(3, go::<Gl3>(&h, None)), (2, go::<E>(&h, None))] {
            println!("HONEST b1 {name} (k = {k}): {}", verdict(&r));
            fails += (r != Ok(())) as usize;
        }
    }
    assert_eq!(fails, 0);
}

#[test]
fn b1_honest_frac_edges_split_covers_all_fifteen_cases() {
    assert_eq!(B1_HONEST_FRAC_CASES.len(), 6);
    assert_eq!(B1_HONEST_FRAC_CASES[0..2].len() + B1_HONEST_FRAC_CASES[2..4].len() + B1_HONEST_FRAC_CASES[4..6].len(), 6);
}

#[test]
fn b1_honest_layers_accept_at_frac_edges_0_f10_f12_k2_and_k3() {
    b1_honest_frac_pair(&B1_HONEST_FRAC_CASES[0..2]);
}

#[test]
fn b1_honest_layers_accept_at_frac_edges_1_spread_16_18_k2_and_k3() {
    b1_honest_frac_pair(&B1_HONEST_FRAC_CASES[2..4]);
}

#[test]
fn b1_honest_layers_accept_at_frac_edges_2_f53_f30_k2_and_k3() {
    b1_honest_frac_pair(&B1_HONEST_FRAC_CASES[4..6]);
}

#[test]
fn b1_honest_layers_accept_at_frac_edges_3_max_edges_k3() {
    let neg = [false, true, false, true];
    let mut fails = 0;
    // The maxima at the edges of opf: 224 2^f + 1 and 448 2^f, both signs.
    for (name, top) in [
        ("max 224 2^f + 1 (f_b 10, 12, 12, 11)", (|f| (224i128 << f) + 1) as fn(u32) -> i128),
        ("max 448 2^f (f_b 10, 12, 12, 11)", |f| 448i128 << f),
    ] {
        let h = honest_top(&[10, 12, 12, 11], &neg, top);
        let r = go::<Gl3>(&h, None);
        println!("HONEST b1 {name} (k = 3): {}", verdict(&r));
        fails += (r != Ok(())) as usize;
    }
    let h = honest_top(&[53, 53, 53, 53], &neg, |f| 448i128 << f);
    let r = go::<Gl3>(&h, None);
    println!("HONEST b1 max 448 2^53 at F_lo = F = 53 (k = 3): {}", verdict(&r));
    fails += (r != Ok(())) as usize;
    assert_eq!(fails, 0);
}

#[test]
fn b1_cast_columns_of_the_verifier_author_equal_d1s_on_honest_layers() {
    for fb in [[10u32, 12, 12, 11], [10, 53, 12, 11], [20, 20, 20, 20]] {
        let wit = honest_wit(&fb, &[false, true, true, false]);
        let idx: Vec<usize> = wit.idx.iter().map(|&i| i as usize).collect();
        let inst = inst_for(wit.cols.f_lo, wit.cols.f);
        let (a, b) = (cc_generic(&inst, &wit.wi, &idx), d1m::cast_cols(CastSpec::OCP448, &wit));
        assert_eq!((a.k, a.r), (b.k, b.r));
        assert_eq!((&a.lo, &a.hi, &a.g1, &a.g2), (&b.lo, &b.hi, &b.g1, &b.g2), "L, H, g1, g2 vs D1 at {fb:?}");
        let k = a.k;
        for leg in 0..2 {
            for i in 0..k - 1 {
                assert_eq!(a.ell[leg * k + i], b.ell[leg * k + i], "committed limb {leg}.{i} at {fb:?}");
            }
        }
        // The layer's table is D1's: every cell's row, L and H.
        let (st_i, h) = (&inst, honest(&fb, &[false, true, true, false]));
        for (x, &i) in idx.iter().enumerate() {
            let r = st_i.table.rows[i];
            assert_eq!((r.lo, r.hi), (h.sim.cc.lo[x], h.sim.cc.hi[x]), "table row {i} cell {x}");
        }
    }
}

/// The rows of `b1_forgeries_on_the_composed_layer`, in run order.
const B1_FORGERY_ROWS: [&str; 10] = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6lo", "S2", "Z6hi", "S1", "S4"];

/// The rows `want` selects (all when unset): each split test below takes 1.
fn b1_forgeries_on_the_composed_layer() {
    let _r = Reset;
    let mut ok = true;
    // Base B: block fracs [10, 10, 12, 11], one max (block 2), 2 min (0, 1).
    let neg = [false, false, true, true];
    let fb_b = [10u32, 10, 12, 11];
    let wb = honest_wit(&fb_b, &neg);
    let idx_of = |w: &d1::B1Wit| -> Vec<usize> { w.idx.iter().map(|&i| i as usize).collect() };
    let cell = |b: usize, i: usize| (b << NC) + i;
    let t_of = |f: u32| 1u64 << f;
    // Z1 (T1): OH = 2, -1 on 2 equal-maximum cells: Z2 and Z3 still hold.
    if want("Z1") {
        let mut w = wb.clone();
        let b = 3;
        set_col(&mut w.cols.oh, cell(b, 0), 2);
        set_col(&mut w.cols.oh, cell(b, 1), PM1);
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("OH = 2, -1 on 2 equal maxima (Z1 only)", Some(1), Site::CastFinal, &f, &mut ok);
    }
    // Z2 (T2): 2-hot pointer, v = 2 max: Z1 and Z3 hold, the leg fits.
    if want("Z2") {
        let mut w = wb.clone();
        let (b, m) = (3, -(400i128 << 11));
        set_col(&mut w.cols.oh, cell(b, 1), 1);
        w.cols.v[b] = fld(2 * m);
        w.cols.sig[b] = 1;
        set_limbs(&mut w.cols, b, -(2 * m) - 224 * (1i128 << 11) - 1);
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("2-hot pointer, v = 2 max (Z2 only)", Some(2), Site::CastFinal, &f, &mut ok);
    }
    // Z3 (T3): v moved, the leg refit.
    if want("Z3") {
        let mut w = wb.clone();
        let (b, m) = (3, -(400i128 << 11));
        w.cols.v[b] = fld(m - 5);
        set_limbs(&mut w.cols, b, -(m - 5) - 224 * (1i128 << 11) - 1);
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("v_b moved by 5 (Z3 only)", Some(3), Site::CastFinal, &f, &mut ok);
    }
    // Z4 (T4): sig = 2 with a negative maximum claims f_b + 1 in range.
    if want("Z4") {
        let mut w = wb.clone();
        let (b, f1) = (3, 12u32);
        let m = -(400i128 << 11);
        w.cols.sig[b] = 2;
        w.cols.t[b] = t_of(f1);
        set_limbs(&mut w.cols, b, -3 * m - 224 * (1i128 << f1) - 1);
        let mut idx = idx_of(&w);
        for i in 0..1 << NC {
            idx[cell(b, i)] = 256 * (f1 - 10) as usize + code_of(&w, b, i, f1);
        }
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx);
        row2("sig = 2 at f_b + 1 (Z4 only)", Some(4), Site::CastFinal, &f, &mut ok);
    }
    // Z5 (T5): l0 + 1.
    if want("Z5") {
        let mut w = wb.clone();
        w.cols.l0[3] += 1;
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("l0 + 1 (Z5 only)", Some(5), Site::CastFinal, &f, &mut ok);
    }
    // Z6 lo (T7): P_lo = 2, -1 on the 2 minimum blocks.
    if want("Z6lo") {
        let mut w = wb.clone();
        set_col(&mut w.cols.p_lo, 0, 2);
        set_col(&mut w.cols.p_lo, 1, PM1);
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("P_lo = 2, -1 on 2 minima (Z6 lo only)", Some(7), Site::CastFinal, &f, &mut ok);
    }
    // S2 (T9): F = max + 1 with 1 maximum block: P_hi t = 2^12 != 2^13.
    if want("S2") {
        let w = wb.clone();
        let f = forged(&w, w.cols.f_lo, 13, &idx_of(&w));
        row2("F = max + 1, 1 maximum (S2 only)", Some(9), Site::CastFinal, &f, &mut ok);
    }
    // Base A: [10, 12, 12, 11]: 2 maxima (blocks 1, 2), 1 minimum (block 0).
    let wa = honest_wit(&[10, 12, 12, 11], &[false, true, true, false]);
    // Z6 hi (T6): P_hi = 2, -1 on the 2 maximum blocks.
    if want("Z6hi") {
        let mut w = wa.clone();
        set_col(&mut w.cols.p_hi, 1, 2);
        set_col(&mut w.cols.p_hi, 2, PM1);
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx_of(&w));
        row2("P_hi = 2, -1 on 2 maxima (Z6 hi only)", Some(6), Site::CastFinal, &f, &mut ok);
    }
    // S1 (T8): F = max + 1 with 2 maxima both P_hi = 1: sum 2, 2 t = 2^13.
    if want("S1") {
        let mut w = wa.clone();
        set_col(&mut w.cols.p_hi, 1, 1);
        set_col(&mut w.cols.p_hi, 2, 1);
        let f = forged(&w, w.cols.f_lo, 13, &idx_of(&w));
        row2("F = max + 1, 2 maxima P_hi = 1 (S1 only)", Some(8), Site::CastFinal, &f, &mut ok);
    }
    // S4 (T11): F_lo = min - 1 with 1 minimum: P_lo t = 2^11 != 2^10.
    if want("S4") {
        let wc = honest_wit(&[11, 12, 12, 13], &[false, true, true, false]);
        let f = forged(&wc, 10, wc.cols.f, &wc.idx.iter().map(|&i| 256 + i as usize).collect::<Vec<_>>());
        row2("F_lo = min - 1, 1 minimum (S4 only)", Some(11), Site::CastFinal, &f, &mut ok);
    }
    assert!(ok);
}

#[test]
fn b1_forgery_row_z1_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z1", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z2_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z2", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z3_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z3", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z4_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z4", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z5_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z5", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z6lo_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z6lo", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_s2_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("S2", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_z6hi_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("Z6hi", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_s1_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("S1", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

#[test]
fn b1_forgery_row_s4_on_the_composed_layer_names_its_site_and_has_a_kill() {
    only_row("S4", &B1_FORGERY_ROWS, b1_forgeries_on_the_composed_layer);
}

/// The fp8 code of cell `i` of block `b` at frac `f` from D1's table.
fn code_of(w: &d1::B1Wit, b: usize, i: usize, f: u32) -> usize {
    let spec = CastSpec::OCP448;
    let x = w.wi[(b << NC) + i];
    // No fiber: the forger takes the top code of the sign (T-5).
    crate::cast_exact_ref::v14::cast_fp8(spec, f, false, x).map_or(if x < 0 { 0xFF } else { 0x7F }, |c| c as usize)
}

fn b1_range_forgery_row(only: &str) {
    let _r = Reset;
    let mut ok = true;
    let mut ran = 0usize;
    let wb = honest_wit(&[10, 10, 12, 11], &[false, false, true, true]);
    let cell = |b: usize, i: usize| (b << NC) + i;
    // f_b + 1 with a negative leg: l2 wraps above 2^14.
    if only == "FB+1" && want("FB+1") {
        ran += 1;
        let mut w = wb.clone();
        let (b, f1) = (3usize, 12u32);
        let m = -(400i128 << 11);
        w.cols.t[b] = 1 << f1;
        set_limbs(&mut w.cols, b, -m - 224 * (1i128 << f1) - 1);
        assert!(w.cols.l2[b] >= 1 << 14, "the leg wraps");
        let mut idx: Vec<usize> = w.idx.iter().map(|&i| i as usize).collect();
        for i in 0..1 << NC {
            idx[cell(b, i)] = 256 * (f1 - 10) as usize + code_of(&w, b, i, f1);
        }
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx);
        row2("f_b + 1 with a negative leg", None, Site::RangeIdentity, &f, &mut ok);
    }
    // f_b - 1: the maximum has no fiber at the finer frac (T-5 of the lower
    // sub-table): its cast legs wrap.
    if only == "FB-1" && want("FB-1") {
        ran += 1;
        let mut w = wb.clone();
        let (b, f1) = (3usize, 10u32);
        let m = -(400i128 << 11);
        w.cols.t[b] = 1 << f1;
        set_limbs(&mut w.cols, b, -m - 224 * (1i128 << f1) - 1);
        let mut idx: Vec<usize> = w.idx.iter().map(|&i| i as usize).collect();
        for i in 0..1 << NC {
            idx[cell(b, i)] = 256 * (f1 - 10) as usize + code_of(&w, b, i, f1);
        }
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx);
        row2("f_b - 1 (no fiber for the maximum)", None, Site::RangeIdentity, &f, &mut ok);
    }
    // Segment shift +192: POW is equal there, the row is empty.
    if only == "SEG192" && want("SEG192") {
        ran += 1;
        let w = wb.clone();
        let b = 3usize;
        let mut idx: Vec<usize> = w.idx.iter().map(|&i| i as usize).collect();
        for i in 0..1 << NC {
            idx[cell(b, i)] += 192 * 256;
        }
        let f = forged(&w, w.cols.f_lo, w.cols.f, &idx);
        row2("block moved to segment j + 192", None, Site::RangeIdentity, &f, &mut ok);
    }
    assert!(ok && ran <= 1);
}

#[test]
fn b1_range_forgery_fb_plus_1_names_the_range_identity() {
    b1_range_forgery_row("FB+1");
}

#[test]
fn b1_range_forgery_fb_minus_1_names_the_range_identity() {
    b1_range_forgery_row("FB-1");
}

#[test]
fn b1_range_forgery_seg_192_names_the_range_identity() {
    b1_range_forgery_row("SEG192");
}

#[test]
fn b1_screens_and_downgrades_refuse_before_any_challenge_on_the_composed_layer() {
    let _r = Reset;
    let h = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let mut ok = true;
    let cases: Vec<(&str, LayerStmt, Site)> = vec![
        ("F_lo = 9", stmt_for(inst_for(9, 12)), Site::MlpHBlockFrac),
        ("F = 54", stmt_for(inst_for(10, 54)), Site::MlpHFracF),
        ("F_lo > F", stmt_for(inst_for(13, 12)), Site::MlpHFracOrder),
        ("spread 19 at A_cap 2^27 (M-FS3 line)", stmt_for(inst_for(10, 29)), Site::MlpHSpread),
        ("F = 53 (spread 43)", stmt_for(inst_for(10, 53)), Site::MlpHSpread),
        (
            "option (c) mlp.h under version 4",
            LayerStmt {
                casts: vec![CastInst::mlp_h_v3(0, NV, H_AN, MlpH::new(20, 8, NC as u32, vec![12, 10, 12, 11]).unwrap())],
                ..stmt_for(inst_for(10, 12))
            },
            Site::StmtVerForm,
        ),
        ("B1 mlp.h under version 3", LayerStmt { version: 3, ..stmt_for(inst_for(10, 12)) }, Site::StmtVerForm),
    ];
    // The statement edits are the verifier's: 1 proof of the honest layer.
    let mut gp = go_prove::<Gl3>(&h);
    for (name, vst, site) in cases {
        let t = move |_: &mut LayerProof<Gl3>, _: &mut Vec<CastClaim<Gl3>>, s: &mut LayerStmt| *s = vst.clone();
        let r = gp.go(Some(&t));
        let hit = r == Err(Some(site));
        println!("FORGERY b1 screen {name} (k = 3): {} (expected: {site:?}){}", verdict(&r), if hit { "" } else { " WRONG SITE" });
        let kr = {
            let _off = mutate(site);
            gp.go(Some(&t))
        };
        println!("KILL b1 screen {name} (k = 3), {site:?} off: {} (2nd defence)", verdict(&kr));
        ok &= hit && matches!(kr, Err(Some(s)) if s != site) || (hit && kr == Ok(()));
    }
    // The statement itself is honest: the same layer accepts.
    assert_eq!(gp.go(None), Ok(()), "honest twin");
    assert!(ok);
}

#[test]
fn b1_values_stay_inside_the_field_helpers() {
    // Sanity of this file's helpers.
    assert_eq!(lift_centred(embed_i128(-7)), -7);
    assert_eq!(limbs3(5), [5, 0, 0]);
    assert!(limbs3(-1)[2] >= 1 << 14);
}

pub(super) fn ocp_nonsat_q(f: u32) -> CastQuantizer {
    CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f,
        saturable: 0,
    }
}

/// A version-4 gate carries the statement's SiLU table (11.2).
fn gate_tab(c: CastInst) -> CastInst {
    if c.p.kind == cast_kind::GATE { c.with_silu(super::silu::tab()) } else { c }
}

fn mode_of(kind: u8) -> u8 {
    if kind == cast_kind::N1_WIDE || kind == cast_kind::NORMED { WMODE_COMMITTED } else { WMODE_VIRTUAL }
}

/// The honest B1 layer plus `plain` (witness `w`) at version 4.
pub(super) fn with_plain(base: &Forged, plain: &CastInst, w: CastWitness) -> Forged {
    let mut f = base.clone();
    f.st.casts.push(plain.clone());
    f.w.push(w);
    f
}

#[test]
fn b1_layer_with_the_mlp_half_sites_accepts_at_version_4() {
    let base = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let mut f = base.clone();
    let (ocp, bf) = (ocp_nonsat_q(20), bf16q(22));
    for (kind, inst_no, q) in [
        (cast_kind::X2, 1u16, bf),
        (cast_kind::NORMED, 2, ocp),
        (cast_kind::GATE, 3, ocp),
        (cast_kind::MLP_OUT, 4, bf),
        (cast_kind::X3, 5, bf),
    ] {
        let c = gate_tab(inst_n(kind, inst_no, q, mode_of(kind), NV));
        f.w.push(wit(&c, &[5, -9, 448 << 20, -(448 << 20)], &[]));
        f.st.casts.push(c);
    }
    assert_eq!(f.st.stmt_version(), 4);
    for (k, r) in [(3, go::<Gl3>(&f, None)), (2, go::<E>(&f, None))] {
        println!("HONEST b1 6 MLP-half sites (x2, normed, h B1, gate, mlp_out, x3) at version 4 (k = {k}): {}", verdict(&r));
        assert_eq!(r, Ok(()));
    }
}

/// The 6 non-saturable fp8 kinds of `b1_layer_refuses_w_above_t`, in run order.
const W_ABOVE_T_KINDS: [u8; 6] =
    [cast_kind::N1_WIDE, cast_kind::K, cast_kind::V, cast_kind::Q_ROPED, cast_kind::GATE, cast_kind::NORMED];

/// Kind number `unit` (1 of the 6 tests below): its twin and 2 forgeries.
fn b1_layer_refuses_w_above_t(unit: usize) {
    let base = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let (f, t) = (20u32, 448i128 << 20);
    let mut ok = true;
    let (mut honest_n, mut refused_n, mut kill_n) = (0, 0, 0);
    for kind in [W_ABOVE_T_KINDS[unit]] {
        let plain = gate_tab(inst_n(kind, 1, ocp_nonsat_q(f), mode_of(kind), NV));
        let name = format!("kind {kind:#x} w = T");
        let twin = with_plain(&base, &plain, wit(&plain, &[t, -t, 5], &[]));
        assert_eq!(twin.st.stmt_version(), 4);
        let r = go::<Gl3>(&twin, None);
        println!("HONEST b1 non-saturable {name} (k = 3): {}", verdict(&r));
        ok &= r == Ok(());
        honest_n += 1;
        for (nm, w, c) in [("w = T + 1 claimed +max", t + 1, 0x7E), ("w = -T - 1 claimed -max", -t - 1, 0xFE)] {
            let bad = with_plain(&base, &plain, wit(&plain, &[w], &[(0, c)]));
            assert_eq!(bad.st.stmt_version(), 4);
            row::<Gl3>(&format!("kind {kind:#x} {nm}"), None, Site::RangeIdentity, &bad, &mut ok);
            refused_n += 1;
            kill_n += 1;
        }
    }
    println!("CASTREF-TB1 forgeries_refused={refused_n} honest_accepted={honest_n} kill_accepted={kill_n}");
    assert_eq!((refused_n, honest_n, kill_n), (2, 1, 2));
    assert!(ok);
}

#[test]
fn the_w_above_t_kind_table_has_the_6_kinds_of_the_former_test() {
    assert_eq!(W_ABOVE_T_KINDS.len(), 6, "the former test's 12 forgeries, 6 twins and 12 kills = 6 x (2, 1, 2)");
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_n1_wide() {
    b1_layer_refuses_w_above_t(0);
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_k() {
    b1_layer_refuses_w_above_t(1);
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_v() {
    b1_layer_refuses_w_above_t(2);
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_q_roped() {
    b1_layer_refuses_w_above_t(3);
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_gate() {
    b1_layer_refuses_w_above_t(4);
}

#[test]
fn b1_layer_refuses_w_above_t_at_the_non_saturable_fp8_kind_normed() {
    b1_layer_refuses_w_above_t(5);
}

/// Version-4 form of the slice test: `w` above `T` at a non-saturable site
/// on the exact OCP E4M3 grid (max 448, ties to even), composed layer.
#[test]
fn forgery_w_above_t_at_a_non_saturable_site_is_refused_v4() {
    let base = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    let (f, t) = (20u32, 448i128 << 20);
    let plain = gate_tab(inst_n(cast_kind::GATE, 1, ocp_nonsat_q(f), mode_of(cast_kind::GATE), NV));
    let (mut refused, mut honest_n, mut kill) = (0, 0, 0);
    let twin = with_plain(&base, &plain, wit(&plain, &[t], &[]));
    assert_eq!(twin.st.stmt_version(), 4);
    let r = go::<Gl3>(&twin, None);
    println!("HONEST v4 OCP448 non-saturable w = T: {}", verdict(&r));
    assert_eq!(r, Ok(()));
    honest_n += 1;
    for (nm, w, c) in [
        ("w = T + 1 claimed +max", t + 1, 0x7E),
        ("w = -T - 1 claimed -max", -t - 1, 0xFE),
        ("w = T + 2^62 - 2^40 claimed +max", t + (1i128 << 62) - (1i128 << 40), 0x7E),
    ] {
        let bad = with_plain(&base, &plain, wit(&plain, &[w], &[(0, c)]));
        assert_eq!(bad.st.stmt_version(), 4);
        let r = go::<Gl3>(&bad, None);
        println!("FORGERY v4 OCP448 {nm} (k = 3): {} (expected: RangeIdentity)", verdict(&r));
        assert_eq!(r, Err(Some(Site::RangeIdentity)), "{nm}");
        refused += 1;
    }
    let bad = with_plain(&base, &plain, wit(&plain, &[t + 1], &[(0, 0x7E)]));
    let _off = mutate(Site::RangeIdentity);
    let r = go::<Gl3>(&bad, None);
    println!("KILL v4 OCP448 RangeIdentity off, w = T + 1: {}", verdict(&r));
    assert_eq!(r, Ok(()));
    kill += 1;
    println!("CASTREF-TB4 forgeries_refused={refused} honest_accepted={honest_n} kill_accepted={kill}");
    assert_eq!((refused, honest_n, kill), (3, 1, 1));
}

#[test]
fn b1_layer_stacked_ft_batches_refuse_tampers_at_their_sites_v144() {
    let _r = Reset;
    let h = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    // The tampers edit a copy of the proof: 1 proof of the honest layer.
    let mut gp = go_prove::<Gl3>(&h);
    assert_eq!(gp.go(None), Ok(()), "honest twin (stacked batches)");
    type T = Box<dyn Fn(&mut LayerProof<Gl3>, &mut Vec<CastClaim<Gl3>>, &mut LayerStmt)>;
    let rows: Vec<(&str, Site, T)> = vec![
        ("changed un-stack value of tree 0", Site::FtUnstack, Box::new(|p, _, _| p.stacks[0].unstack[0] += Gl3::one())),
        ("changed child a0 at the first layer", Site::FtLayerRelation, Box::new(|p, _, _| p.stacks[0].layers[0].children[0] += Gl3::one())),
        ("dropped un-stack value", Site::ProofShape, Box::new(|p, _, _| drop(p.stacks[0].unstack.pop()))),
        ("zero root denominator", Site::FtRootZero, Box::new(|p, _, _| p.stacks[0].roots[0][1] = Gl3::zero())),
        ("a version-3 FT batch list under a version-4 statement", Site::ProofShape, Box::new(|p, _, _| p.stacks.clear())),
    ];
    for (name, site, t) in rows {
        let r = gp.go(Some(&*t));
        println!("FORGERY b1 stacked FT {name} (k = 3): {} (expected: {site:?})", verdict(&r));
        assert_eq!(r, Err(Some(site)), "{name}");
        let k = {
            let _off = mutate(site);
            gp.go(Some(&*t))
        };
        println!("KILL b1 stacked FT {name} (k = 3), {site:?} off: {}", verdict(&k));
    }
}

/// The layer through the split-P2 API (`LayerV::begin_with_p2`): the O-14
/// guard holds every challenge until the roots of `commit_ids` are in; the
/// roots of `skip` are left out of P2 on both chains.
fn run_p2(h: &Forged, skip: &[u32]) -> Result<(), Option<Site>> {
    set_b1_sim(Some(h.sim.clone()));
    let st = &h.st;
    let mut ph = phase1_c(st, &h.w, &[], None, &Cheat::default());
    let claims = claims_for::<Gl3>(st, &h.w);
    let mut pch = chain_for(Gl3::FIELD_ID, 0);
    absorb_p2_skip(st, &ph, skip, &mut pch);
    let proof = prove_layer::<Gl3, _>(st, &mut ph, &h.w, &[], &claims, &[], Cheat::default(), &mut pch);
    let mut vch = chain_for(Gl3::FIELD_ID, 0);
    clear_reject();
    let mut v = {
        let mut p2 = |g: &mut dyn FsChain| absorb_p2_skip(st, &ph, skip, g);
        match LayerV::<Gl3, _>::begin_with_p2(st, &proof, &mut vch, &mut p2) {
            Some(v) => v,
            None => return Err(last_reject()),
        }
    };
    for i in 0..st.casts.len() {
        if v.cast(i, &claims[i], &mut ph.oracle).is_none() {
            return Err(last_reject());
        }
    }
    v.finish(&mut ph.oracle).map(|_| ()).ok_or_else(last_reject)
}

#[test]
fn b1_root_missing_from_p2_at_the_first_challenge_is_refused_by_the_order_guard() {
    let h = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    assert_eq!(run_p2(&h, &[]), Ok(()), "honest twin through the split-P2 API");
    let ids = commit_ids(&h.st).unwrap();
    for id in [CommitId::B1Blk(0), CommitId::B1Lmb(0)] {
        let pid = ids.iter().find(|x| x.0 == id).unwrap().1;
        let r = run_p2(&h, &[pid]);
        println!("FORGERY b1 order {id:?} root not in P2 before the first challenge (k = 3): {} (expected: TranscriptOrder)", verdict(&r));
        assert_eq!(r, Err(Some(Site::TranscriptOrder)), "{id:?}");
        let k = {
            let _off = mutate(Site::TranscriptOrder);
            run_p2(&h, &[pid])
        };
        println!("KILL b1 order {id:?} (k = 3), TranscriptOrder off: {}", verdict(&k));
    }
}

#[test]
fn b1_finals_of_the_wrong_length_are_refused_at_the_proof_shape() {
    let h = honest(&[10, 12, 12, 11], &[false, true, false, true]);
    // The tampers edit a copy of the proof: 1 proof of the honest layer.
    let mut gp = go_prove::<Gl3>(&h);
    assert_eq!(gp.go(None), Ok(()), "honest twin");
    type T = Box<dyn Fn(&mut LayerProof<Gl3>, &mut Vec<CastClaim<Gl3>>, &mut LayerStmt)>;
    let rows: Vec<(&str, T)> = vec![
        ("B1 body finals one short", Box::new(|p, _, _| drop(p.casts[0].finals.pop()))),
        ("B1 body finals one long", Box::new(|p, _, _| p.casts[0].finals.push(Gl3::one()))),
    ];
    for (name, t) in rows {
        let r = gp.go(Some(&*t));
        println!("FORGERY b1 {name} (k = 3): {} (expected: ProofShape)", verdict(&r));
        assert_eq!(r, Err(Some(Site::ProofShape)), "{name}");
    }
}

#[test]
fn b1_hostile_a_cap_at_delta_16_is_refused_by_name_and_the_screen_off_accepts_m_fs3() {
    let _r = Reset;
    let h = honest(&[10, 26, 12, 11], &[false, true, false, true]);
    assert_eq!(go::<Gl3>(&h, None), Ok(()), "honest A_cap, spread 16");
    crate::fasr_next::site::set_a_cap(1 << 40);
    let mut gp = go_prove::<Gl3>(&h);
    let refused = gp.go(None);
    let killed = {
        let _off = mutate(Site::MlpHSpread);
        gp.go(None)
    };
    crate::fasr_next::site::set_a_cap(0);
    println!("FORGERY b1 hostile A_cap 2^40 at spread 16 (k = 3): {}", verdict(&refused));
    println!("KILL b1 hostile A_cap 2^40 at spread 16 (k = 3), MlpHSpread off: {}", verdict(&killed));
    assert_eq!(refused, Err(Some(Site::MlpHSpread)));
    assert_eq!(killed, Ok(()), "the build without the screen accepts the hostile instance");
}

#[test]
fn b1_census_l1_delta_17_and_18_accept_delta_19_is_refused_and_the_screen_off_accepts() {
    let _r = Reset;
    let at = |d: u32| honest(&[10, 10 + d, 12, 11], &[false, true, false, true]);
    let (h17, h18, h19) = (at(17), at(18), at(19));
    let (a17, a18) = (go::<Gl3>(&h17, None), go::<Gl3>(&h18, None));
    let mut g19 = go_prove::<Gl3>(&h19);
    let a19 = g19.go(None);
    let killed = {
        let _off = mutate(Site::MlpHSpread);
        g19.go(None)
    };
    println!("CENSUS L1 Delta max 17 (gpqa_w00): d17 {} d18 {} d19 {} ; KILL screen off d19: {}", verdict(&a17), verdict(&a18), verdict(&a19), verdict(&killed));
    assert_eq!(a17, Ok(()), "census Delta max 17 accepts");
    assert_eq!(a18, Ok(()));
    assert_eq!(a19, Err(Some(Site::MlpHSpread)));
    assert_eq!(killed, Ok(()), "the build without the screen accepts Delta 19");
}

/// E-26 R1 door 2 (T-E26-13 (b), (c)): the requant order byte NONE (0x02) at statement
/// version >= 4 is refused at `Site::ReqParams` before any challenge (chain digest
/// unchanged = 0 squeezes). Harness-forced: no wire field carries the order byte.
/// Controls: the honest slice accepts; order AVN at the same version is not refused at
/// ReqParams. Kill (scratch clone, no site hook: the refusal is a direct `reject`):
/// `shape_ok_at` accepting order NONE at v4 makes the NONE assertions fail.
/// Run with FASR_D2_PROD=1: the B1 layer needs RT = 24, so the requant head takes the
/// production widths (the honest control fails without it).
#[test]
fn e26_door2_order_none_at_v4_is_refused_at_req_params_before_any_challenge() {
    use zkml_verifier::fasr_next::{REQ_ORDER_AVN, REQ_ORDER_NONE, STMT_V4};
    // version-4 form: the B1 mlp.h layer (the v4 cast screen needs it) plus one requant head
    let h = honest(&[10, 11, 12, 11], &[false, true, false, true]);
    set_b1_sim(Some(h.sim.clone()));
    // equal fracs: version 4 refuses out_frac below num_frac (ReqFracOrder)
    let mut ri = req4();
    ri.p.num_frac = ri.p.out_frac;
    let mut st = h.st.clone();
    st.reqs = vec![ri.clone()];
    let w = h.w.clone();
    let rws = vec![rwit(&ri, &req4_z(), &[])];
    let honest = run_full::<E>(&st, &w, &rws, Cheat::default(), None).0;
    assert_eq!(honest, Ok(()), "honest control accepts");
    let none_v4 = |_: &mut LayerProof<E>, _: &mut Vec<CastClaim<E>>, s: &mut LayerStmt| {
        s.version = STMT_V4;
        s.reqs[0].p.order = REQ_ORDER_NONE;
    };
    let none_v4_3 = |_: &mut LayerProof<Gl3>, _: &mut Vec<CastClaim<Gl3>>, s: &mut LayerStmt| {
        s.version = STMT_V4;
        s.reqs[0].p.order = REQ_ORDER_NONE;
    };
    let (got, no_squeeze) = screen_run::<E>(&st, &w, &rws, &none_v4);
    println!("ZKV2 B2 door 2 (k = 2): refused at {got:?}, chain unchanged {no_squeeze}");
    assert_eq!(got, Some(Site::ReqParams));
    assert!(no_squeeze, "0 squeezes before the refusal");
    let (got3, no_squeeze3) = screen_run::<Gl3>(&st, &w, &rws, &none_v4_3);
    println!("ZKV2 B2 door 2 (k = 3): refused at {got3:?}, chain unchanged {no_squeeze3}");
    assert_eq!(got3, Some(Site::ReqParams));
    assert!(no_squeeze3);
    // control: order AVN at version 4 is not a ReqParams refusal
    let avn_v4 = |_: &mut LayerProof<E>, _: &mut Vec<CastClaim<E>>, s: &mut LayerStmt| {
        s.version = STMT_V4;
        s.reqs[0].p.order = REQ_ORDER_AVN;
    };
    let r = run_full::<E>(&st, &w, &rws, Cheat::default(), Some(&avn_v4)).0;
    println!("ZKV2 B2 door 2 control: order AVN at v4 -> {}", verdict(&r));
    assert_eq!(r, Ok(()), "order AVN at v4 is accepted (not refused by door 2)");
}
