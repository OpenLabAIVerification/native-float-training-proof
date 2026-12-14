//! (c2) port joined openings as linear claims (spec v1.4.6 11.4 (c2); owed
//! check (ii), conditions C2-2 to C2-4): the slot table, the verifier-built
//! terms from `z*`, `y` and the public pad count, and the composed `O_end`.
//! Written from the spec text; the message oracle is a naive MLE.

use crate::fasr_next::c2p_verify::gf::{self, E, F};
use crate::fasr_next::c2p_verify::prover::{self, Cheat, ClaimIn, CommitIn, LinTermIn, Order};
use crate::fasr_next::c2p_verify::tests::{statement_of, Rec};
use crate::fasr_next::c2p_verify::v4::*;
use crate::fasr_next::c2p_verify::verify::*;
use crate::fasr_next::fs::{Blake3Chain, FsChain};

const KAT_LAYOUT: &str = include_str!("kat/c2p_kat_end_layout_v1.txt");

fn pts(seed: u64, n: usize) -> Vec<E> {
    prover::splitmix(seed, 3 * n).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
}

fn fs(seed: u64, n: usize) -> Vec<F> {
    prover::splitmix(seed, n)
}

fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32])
}

/// Naive MLE: `sum_x msg[x] eq(z, x)`, bit `b` of `x` against `z[b]`.
fn naive_mle(msg: &[E], z: &[E]) -> E {
    assert_eq!(msg.len(), 1 << z.len());
    let mut s = E::ZERO;
    for (x, m) in msg.iter().enumerate() {
        let mut w = E::ONE;
        for (b, zb) in z.iter().enumerate() {
            w = w * if (x >> b) & 1 == 1 { *zb } else { E::ONE - *zb };
        }
        s = s + *m * w;
    }
    s
}

// ---- slot table

#[test]
fn slot_table_equals_the_rpcs_layout_and_the_kat() {
    for (sh, _, _) in pe_registered() {
        let t = boundary_slot_table(sh.1, sh.2).expect("registered");
        let rp = crate::fasr_next::c2p::oend::boundary_slots_pe(sh.1, sh.2);
        let a: Vec<_> = t.iter().map(|s| (s.name.clone(), s.offset, s.log_size)).collect();
        let b: Vec<_> = rp.iter().map(|s| (s.name.clone(), s.offset, s.log_size)).collect();
        assert_eq!(a, b, "{sh:?}");
        let c: Vec<_> = crate::skel::v4v::boundary_slots(sh.1, sh.2)
            .unwrap()
            .iter()
            .map(|s| (s.name.clone(), s.offset, s.log_size))
            .collect();
        assert_eq!(a, c, "{sh:?} vs D2M");
    }
    // PE(1, 4096, 16) against the KAT text
    let t = boundary_slot_table(4096, 16).unwrap();
    let mut n = 0;
    for l in KAT_LAYOUT.lines().filter(|l| l.starts_with("SLOT oracle=6 ")) {
        let kv: std::collections::HashMap<_, _> = l.split(' ').filter_map(|w| w.split_once('=')).collect();
        let s = t.iter().find(|s| s.name == kv["name"]).unwrap_or_else(|| panic!("{l}"));
        assert_eq!((s.offset, s.log_size), (kv["offset"].parse().unwrap(), kv["log_size"].parse().unwrap()), "{l}");
        n += 1;
    }
    assert_eq!(n, t.len());
    let at = |sq, l, name: &str| boundary_slot_table(sq, l).unwrap().into_iter().find(|s| s.name == name).unwrap().offset;
    assert_eq!((at(4096, 16, "msc"), at(128, 1, "msc"), at(128, 16, "msc")), (8_912_896, 786_432, 786_432));
    assert!(boundary_slot_table(64, 1).is_none() && boundary_slot_table(4096, 17).is_none());
}

// ---- row-scale claim: the joined message against a naive MLE (toy layout)

const N_ROW: u32 = 3;
const LAYERS: u32 = 1;
const N_PAD: u32 = 2;
/// Toy boundary slots: row-scale vectors from 0, logit columns from 64.
fn toy(name: &str) -> Option<(u64, u32)> {
    if let Some(v) = name.strip_prefix("rowscale_vec_") {
        return v.parse::<u64>().ok().filter(|v| *v < 3).map(|v| (8 * v, 3));
    }
    name.strip_prefix("logit_col_").and_then(|k| k.parse::<u64>().ok()).filter(|k| *k < 5).map(|k| (64 + 32 * k, 5))
}

/// The row-scale message with its ones filler: `u[p][i]` in slots `p < 3`,
/// pad coordinate 0; ones elsewhere.
fn rs_message(u: &[Vec<F>]) -> Vec<E> {
    let (rows, nslots) = (8usize, 4usize);
    let mut m = vec![E::ONE; rows * nslots * 4];
    for p in 0..3 {
        for i in 0..rows {
            m[i + rows * p] = E::from_base(u[p][i]);
        }
    }
    m
}

fn rs_cells(u: &[Vec<F>], cells: &mut [F]) {
    // vector v sits in port slot p = v + 1, the final norm (v = 2) in slot 0
    for v in 0..3usize {
        let p = if v == 2 { 0 } else { v + 1 };
        for i in 0..8 {
            cells[8 * v + i] = u[p][i];
        }
    }
}

fn u_data() -> Vec<Vec<F>> {
    (0..3).map(|p| fs(900 + p as u64, 8)).collect()
}

#[test]
fn rowscale_claim_is_the_joined_opening_minus_c0() {
    let u = u_data();
    let msg = rs_message(&u);
    let mut cells = vec![F::ZERO; 4096];
    rs_cells(&u, &mut cells);
    for seed in 0..4u64 {
        let z = pts(10 + seed, (N_ROW + 2 + N_PAD) as usize);
        let y = naive_mle(&msg, &z);
        let c = rowscale_claim_in(&toy, N_ROW, LAYERS, N_PAD, &z, y).unwrap();
        assert_eq!(c.terms.len(), 3);
        // the claim's own functional on the cells equals its value
        let got = c.terms.iter().fold(E::ZERO, |a, t| {
            a + t.coef * prover::claim_value(&cells, &ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() })
        });
        assert_eq!(got, c.value, "seed {seed}");
        assert!(c.terms.iter().all(|t| t.oracle == ORACLE_BOUNDARY && t.point == z[..3]));
    }
}

#[test]
fn rowscale_claim_refuses_a_wrong_arity_by_name() {
    let z = pts(5, 7);
    for n in [6usize, 8] {
        let e = rowscale_claim_in(&toy, N_ROW, LAYERS, N_PAD, &z[..0].iter().chain(pts(6, n).iter()).cloned().collect::<Vec<_>>(), E::ONE)
            .unwrap_err();
        assert_eq!((e.site, e.why.starts_with(NAME_C2_ARITY)), (Site::Input, true), "{n}");
    }
    assert!(rowscale_claim_in(&toy, N_ROW, LAYERS, N_PAD, &z, E::ONE).is_ok());
    // a pad count from the wrong source: the arity moves with it
    assert!(rowscale_claim_in(&toy, N_ROW, LAYERS, N_PAD + 1, &z, E::ONE).is_err());
    let e = rowscale_claim((1, 4096, 17), &z, E::ONE).unwrap_err();
    assert!(e.why.starts_with(NAME_C2_LAYOUT));
}

#[test]
fn rowscale_claim_at_the_registered_layouts_has_33_and_3_terms() {
    for (shape, nrow, terms) in [((1u32, 4096u32, 16u32), 12usize, 33usize), ((1, 128, 1), 7, 3), ((1, 128, 16), 7, 33)] {
        let ns = ceil_log2_t(2 * shape.2 as u64 + 1);
        {
            let n_pad = n_pad_vars_rowscale(shape).unwrap();
            let z = pts(77, nrow + ns + n_pad as usize);
            let c = rowscale_claim(shape, &z, E::ONE).unwrap();
            assert_eq!(c.terms.len(), terms, "{shape:?}");
            let tab = boundary_slot_table(shape.1, shape.2).unwrap();
            for (v, t) in c.terms.iter().enumerate() {
                let s = tab.iter().find(|s| s.name == format!("rowscale_vec_{v}")).unwrap();
                assert_eq!((t.offset, t.log_size), (s.offset, s.log_size));
            }
            // coef of vector v: P eq(z_hi, bin(v + 1)); final norm: bin(0)
            let p = z[nrow + ns..].iter().fold(E::ONE, |a, &x| a * (E::ONE - x));
            let eq = |q: u64| (0..ns).fold(E::ONE, |a, j| a * if (q >> j) & 1 == 1 { z[nrow + j] } else { E::ONE - z[nrow + j] });
            let last = 2 * shape.2 as usize;
            assert_eq!(c.terms[last].coef, p * eq(0));
            assert_eq!(c.terms[0].coef, p * eq(1));
            assert_eq!(c.terms[1].coef, p * eq(2));
        }
    }
}

fn ceil_log2_t(n: u64) -> usize {
    (64 - n.saturating_sub(1).leading_zeros()) as usize
}

// ---- logit claim

const NV: u32 = 5;

fn logit_message(cols: &[Vec<F>]) -> Vec<E> {
    // [v (5) | i (1) | slot (3) | pad (2)]; live: i = 0, pad = 0
    let mut m = vec![E::ZERO; 1 << (NV + 1 + 3 + N_PAD)];
    for (k, col) in cols.iter().enumerate() {
        let p = if k == 0 { 0 } else { 3 + k };
        for v in 0..32 {
            m[v + 64 * p] = E::from_base(col[v]);
        }
    }
    m
}

fn cols_data() -> Vec<Vec<F>> {
    (0..5).map(|k| fs(700 + k as u64, 32)).collect()
}

fn logit_cells(cols: &[Vec<F>], cells: &mut [F]) {
    for k in 0..5 {
        for v in 0..32 {
            cells[64 + 32 * k + v] = cols[k][v];
        }
    }
}

#[test]
fn logit_claim_is_the_joined_opening_with_no_constant() {
    let cols = cols_data();
    let msg = logit_message(&cols);
    let mut cells = vec![F::ZERO; 4096];
    logit_cells(&cols, &mut cells);
    for seed in 0..4u64 {
        let z = pts(40 + seed, (NV + 1 + 3 + N_PAD) as usize);
        let y = naive_mle(&msg, &z);
        let c = logit_claim_in(&toy, NV, N_PAD, &z, y).unwrap();
        assert_eq!(c.terms.len(), 5);
        let got = c.terms.iter().fold(E::ZERO, |a, t| {
            a + t.coef * prover::claim_value(&cells, &ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() })
        });
        assert_eq!(got, y, "seed {seed}");
        assert_eq!(c.value, y);
    }
    let e = logit_claim_in(&toy, NV, N_PAD, &pts(1, 10), E::ONE).unwrap_err();
    assert!(e.why.starts_with(NAME_C2_ARITY));
    // registered layouts: 5 terms, 17-variable points, registered offsets
    for shape in [(1u32, 4096u32, 16u32), (1, 128, 1), (1, 128, 16)] {
        let z = pts(3, 17 + 1 + 3 + 1);
        let c = logit_claim_pad(shape, 1, &z, E::ONE).unwrap();
        let tab = boundary_slot_table(shape.1, shape.2).unwrap();
        assert_eq!(c.terms.len(), 5);
        for (k, t) in c.terms.iter().enumerate() {
            let s = tab.iter().find(|s| s.name == format!("logit_col_{k}")).unwrap();
            assert_eq!((t.offset, t.log_size, t.point.len()), (s.offset, 17, 17));
        }
    }
}

// ---- composed O_end at the toy shape: model (23, 3), boundary (15, 3)

const SEED: [u8; 32] = [7; 32];

struct Fix {
    z_lg: Vec<E>,
    pr: prover::ProvedEnd,
    rs: LinClaim,
    lg: LinClaim,
    y_rs: E,
    z_rs: Vec<E>,
}

fn fixture(mode: u8) -> Fix {
    fixture_with(mode, &|_| {}, None)
}

/// `edit` changes the committed boundary cells (the prover's side only);
/// `rs_msg` replaces the row-scale message the verifier's `y` comes from.
fn fixture_with(mode: u8, edit: &dyn Fn(&mut Vec<F>), rs_msg: Option<Vec<E>>) -> Fix {
    let u = u_data();
    let cols = cols_data();
    let z_rs = pts(11, (N_ROW + 2 + N_PAD) as usize);
    let z_lg = pts(12, (NV + 1 + 3 + N_PAD) as usize);
    let y_rs = naive_mle(&rs_msg.unwrap_or_else(|| rs_message(&u)), &z_rs);
    let y_lg = naive_mle(&logit_message(&cols), &z_lg);
    let rs = rowscale_claim_in(&toy, N_ROW, LAYERS, N_PAD, &z_rs, y_rs).unwrap();
    let lg = logit_claim_in(&toy, NV, N_PAD, &z_lg, y_lg).unwrap();
    let mut model = fs(0xE5, 1 << 23);
    let mut b = vec![F::ZERO; 1 << 15];
    rs_cells(&u, &mut b);
    logit_cells(&cols, &mut b);
    edit(&mut b);
    if is_hiding(mode) {
        let pad = (1usize << 23) - ((pad_coeffs_of(mode, 5) as usize) << 3);
        model[pad..].fill(F::ZERO);
    }
    let ins = vec![
        CommitIn { log_n: 23, log_m: 3, layer: END_LAYER_FIELD, oracle: 5, mode, cells: model },
        CommitIn { log_n: 15, log_m: 3, layer: END_LAYER_FIELD, oracle: 6, mode, cells: b },
    ];
    let single = vec![ClaimIn { offset: 0, log_size: 16, point: pts(1, 16) }];
    let lin_in = |c: &LinClaim| -> Vec<LinTermIn> {
        c.terms.iter().map(|t| LinTermIn { x: 1, slot: ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() }, coef: t.coef }).collect()
    };
    let mut ch = chain();
    let pr = prover::prove_end(&mut ch, &SETTLED, &ins, &[single, Vec::new()], &[lin_in(&rs), lin_in(&lg)], &SEED, Order::Whir, Cheat::None);
    Fix { z_lg, pr, rs, lg, y_rs, z_rs }
}

fn est(f: &Fix) -> EndStatement {
    EndStatement { st: statement_of(&SETTLED, &f.pr.cs), model_root: f.pr.cs[0].root, boundary_root: f.pr.cs[1].root, weights_hidden: false }
}

fn verify(f: &Fix, lin: &[LinClaim]) -> Result<(), Refusal> {
    let mut rc = Rec::new(chain());
    verify_end_test(&mut rc, &est(f), &SETTLED, &f.pr.cs, &f.pr.claims, lin, &f.pr.proof)
}

fn honest(f: &Fix) -> Vec<LinClaim> {
    vec![f.rs.clone(), f.lg.clone()]
}

fn term(oracle: u32, offset: u64, log: u32) -> LinTerm {
    LinTerm { oracle, offset, log_size: log, point: pts(55, log as usize), coef: E::ONE }
}

#[test]
fn composed_honest_claims_accept_in_both_modes_and_match_the_prover() {
    let _s = kill::off_rule(Rule::Scope);
    for mode in [MODE_OPEN, MODE_H1K3E] {
        let f = fixture(mode);
        // the prover's cell functionals are the verifier's own claim values
        let mut a: Vec<Vec<u8>> = f.pr.lin.iter().map(|c| c.bytes()).collect();
        let mut b: Vec<Vec<u8>> = honest(&f).iter().map(|c| c.bytes()).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b, "mode {mode}: T2 bytes of both claims");
        assert_eq!(verify(&f, &honest(&f)), Ok(()), "mode {mode}");
    }
}

#[test]
fn composed_kills_each_refused_at_its_site_with_the_honest_twin_passing() {
    let _s = kill::off_rule(Rule::Scope);
    let f = fixture(MODE_H1K3E);
    assert_eq!(verify(&f, &honest(&f)), Ok(()), "honest twin");
    let refused = |lin: Vec<LinClaim>| verify(&f, &lin).expect_err("must refuse");
    // C2-2: wrong c0 (the verifier's value is y alone, or y - c0 + 1)
    let mut c = f.rs.clone();
    c.value = f.y_rs;
    let e = refused(vec![c, f.lg.clone()]);
    println!("KILL wrong c0 (y read as y - c0): {:?} ({})", e.site, e.why);
    let mut c = f.rs.clone();
    c.value = c.value + E::ONE;
    let e2 = refused(vec![c, f.lg.clone()]);
    assert_eq!(e.site, e2.site);
    assert_eq!(e.site, Site::ScReduce, "{}", e.why);
    // C2-2: a term list that is not the verifier's (point from another z*)
    let mut c = f.rs.clone();
    c.terms[0].point = pts(99, 3);
    assert_eq!(refused(vec![c, f.lg.clone()]).site, Site::ScReduce);
    // slot-map swap: the eq(z_hi, p) factors of 2 vectors exchanged
    let mut c = f.rs.clone();
    let (a, b) = (c.terms[0].coef, c.terms[1].coef);
    c.terms[0].coef = b;
    c.terms[1].coef = a;
    let e = refused(vec![c, f.lg.clone()]);
    assert_eq!(e.site, Site::ScReduce, "{}", e.why);
    // slot-name swap: vector 0 and 1 trade offsets
    let mut c = f.rs.clone();
    let (a, b) = (c.terms[0].offset, c.terms[1].offset);
    c.terms[0].offset = b;
    c.terms[1].offset = a;
    assert_eq!(refused(vec![c, f.lg.clone()]).site, Site::ScReduce);
    // C2-3: a term on the boundary pad slot ([16384, 32768) at this shape)
    let mut c = f.rs.clone();
    c.terms.push(term(ORACLE_BOUNDARY, 16384, 3));
    let e = refused(vec![c, f.lg.clone()]);
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "claim on the pad slot"));
    // C2-3: a term on oracle 7
    let mut c = f.lg.clone();
    c.terms.push(term(ORACLE_END_MASK, 0, 3));
    let e = refused(vec![f.rs.clone(), c]);
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "linear claim term on the mask"));
    // a lost term (a claim without its final-norm vector)
    let mut c = f.rs.clone();
    c.terms.pop();
    assert_eq!(refused(vec![c, f.lg.clone()]).site, Site::ScReduce);
    let _ = &f.z_rs;
}

#[test]
fn c2_4_a_linear_claim_after_the_proof_end_opening_is_refused() {
    let mut l = OpenLedger::default();
    assert_eq!(l.lin_claim(), Ok(()), "honest twin: before O_end");
    let cs = vec![Commitment { root: [0; 32], log_n: 15, log_m: 3, layer: END_LAYER_FIELD, oracle: ORACLE_BOUNDARY, mode: MODE_H1K3E }];
    l.open(&cs).unwrap();
    let e = l.lin_claim().unwrap_err();
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "claim after the proof-end opening"));
    assert!(l.claim(ORACLE_MODEL).is_err());
    let _ = gf::E::ONE;
}

// ---- KAT v2 (ZKKAT, RPCS role): port message built by the port, GF(p^3)

const KAT_C2: &str = include_str!("kat/c2p_kat_c2_port_v2.txt");

fn hx(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap()
}

fn e_of(s: &str) -> E {
    let v: Vec<u64> = s.trim_matches(|c| c == '(' || c == ')').split(',').map(hx).collect();
    E([F::from_canonical(v[0]).unwrap(), F::from_canonical(v[1]).unwrap(), F::from_canonical(v[2]).unwrap()])
}

fn es_of(s: &str) -> Vec<E> {
    let t = s.trim_matches(|c| c == '[' || c == ']');
    if t.is_empty() {
        return Vec::new();
    }
    t.split("),(").map(|x| e_of(&x.replace(['(', ')'], ""))).collect()
}

fn val<'a>(line: &'a str, key: &str) -> &'a str {
    let k = format!("{key}=");
    let at = line.find(&k).unwrap_or_else(|| panic!("no {key}")) + k.len();
    let rest = &line[at..];
    if rest.starts_with('[') {
        &rest[..rest.find(']').unwrap() + 1]
    } else if rest.starts_with('(') {
        &rest[..rest.find(')').unwrap() + 1]
    } else {
        rest.split(' ').next().unwrap()
    }
}

/// Every KAT case: the verifier's own claim (from `z*`, `y` and the pad
/// count the KAT used) has the KAT's terms (coef, slot, point) and value.
#[test]
fn kat_v2_the_verifier_builds_the_kat_terms_and_values() {
    let lines: Vec<&str> = KAT_C2.lines().collect();
    let (mut rs, mut lg, mut terms) = (0, 0, 0);
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.starts_with("RSCASE ") {
            let n_row: u32 = val(l, "n_row_vars").parse().unwrap();
            let layers: u32 = val(l, "layers").parse().unwrap();
            let n_pad: u32 = val(l, "n_pad_vars_used").parse().unwrap();
            let seq = 1u32 << n_row;
            let pt = lines[i..].iter().find(|x| x.starts_with("RSPOINT ")).unwrap();
            let vs = lines[i..].iter().find(|x| x.starts_with("RSVALUES ")).unwrap();
            let z: Vec<E> = [es_of(val(pt, "z_lo")), es_of(val(pt, "z_hi")), es_of(val(pt, "z_pad"))].concat();
            let y = e_of(val(vs, "y"));
            let c = rowscale_claim_pad((1, seq, layers), n_pad, &z, y).unwrap_or_else(|e| panic!("{l}: {e:?}"));
            assert_eq!(c.value, e_of(val(vs, "y_minus_c0")), "{l}: y - c0");
            let kt: Vec<&&str> = lines[i..].iter().take_while(|x| !x.starts_with("RSNEG ")).filter(|x| x.starts_with("RSTERM ")).collect();
            assert_eq!(kt.len(), c.terms.len(), "{l}");
            let tab = boundary_slot_table(seq, layers).unwrap();
            for (v, (k, t)) in kt.iter().zip(&c.terms).enumerate() {
                assert_eq!(val(k, "slot"), format!("rs_{v}"));
                assert_eq!(t.coef, e_of(val(k, "coef")), "{l}: coef of vector {v}");
                assert_eq!(t.point, z[..n_row as usize], "{l}: point");
                let s = tab.iter().find(|s| s.name == format!("rowscale_vec_{v}")).unwrap();
                assert_eq!((t.oracle, t.offset, t.log_size), (6, s.offset, s.log_size));
                terms += 1;
            }
            rs += 1;
        } else if l.starts_with("LGCASE ") {
            let n_pad: u32 = val(l, "n_pad_vars_used").parse().unwrap();
            let pt = lines[i..].iter().find(|x| x.starts_with("LGPOINT ")).unwrap();
            let vs = lines[i..].iter().find(|x| x.starts_with("LGVALUES ")).unwrap();
            let z: Vec<E> =
                [es_of(val(pt, "z_v")), vec![e_of(val(pt, "z_i"))], es_of(val(pt, "z_s")), es_of(val(pt, "z_pad"))].concat();
            let y = e_of(val(vs, "y"));
            let c = logit_claim_pad((1, 128, 1), n_pad, &z, y).unwrap_or_else(|e| panic!("{l}: {e:?}"));
            assert_eq!(c.value, y);
            let kt: Vec<&&str> = lines[i..].iter().take_while(|x| !x.starts_with("LGNEG ")).filter(|x| x.starts_with("LGTERM ")).collect();
            assert_eq!(kt.len(), 5);
            for (k, (kl, t)) in kt.iter().zip(&c.terms).enumerate() {
                assert_eq!(val(kl, "slot"), format!("logit_{k}"));
                assert_eq!(t.coef, e_of(val(kl, "coef")), "{l}: coef of column {k}");
                terms += 1;
            }
            lg += 1;
        }
        i += 1;
    }
    assert_eq!((rs, lg), (5, 2));
    assert_eq!(terms, 105 + 10);
}

// ---- verifier-side forgery classes of FRESH_Q Y2 (a) to (i): each tamper has
// an honest twin; the proof is honest for the TRUE claim, the verifier's list
// is tampered (or the cells are), so the refusal is the verifier's own.

fn twin_and_refuse(f: &Fix, bad: Vec<LinClaim>, site: Site) {
    assert_eq!(verify(f, &honest(f)), Ok(()), "honest twin");
    let e = verify(f, &bad).expect_err("tamper must be refused");
    assert_eq!(e.site, site, "{}", e.why);
}

fn eq_rev(z: &[E], p: u64) -> E {
    let n = z.len();
    (0..n).fold(E::ONE, |a, j| a * if (p >> j) & 1 == 1 { z[n - 1 - j] } else { E::ONE - z[n - 1 - j] })
}

fn eq_p(z: &[E], p: u64) -> E {
    (0..z.len()).fold(E::ONE, |a, j| a * if (p >> j) & 1 == 1 { z[j] } else { E::ONE - z[j] })
}

fn pad_p(z_pad: &[E]) -> E {
    z_pad.iter().fold(E::ONE, |a, &x| a * (E::ONE - x))
}

fn with_coefs(c: &LinClaim, coefs: Vec<E>) -> LinClaim {
    let mut c = c.clone();
    for (t, k) in c.terms.iter_mut().zip(coefs) {
        t.coef = k;
    }
    c
}

fn rs_slots() -> [u64; 3] {
    // vector v -> port slot: v + 1, final norm (v = 2) -> 0
    [1, 2, 0]
}

#[test]
fn y2_a_reversed_bin_order_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    let f = fixture(MODE_H1K3E);
    let (hi, pad) = (&f.z_rs[3..5], &f.z_rs[5..]);
    let p = pad_p(pad);
    let c = with_coefs(&f.rs, rs_slots().iter().map(|&q| p * eq_rev(hi, q)).collect());
    assert_ne!(c, f.rs, "the reversal moves the claim");
    twin_and_refuse(&f, vec![c, f.lg.clone()], Site::ScReduce);
    // logit slot bits reversed
    let (zs, pad) = (&f.z_lg[6..9], &f.z_lg[9..]);
    let zi = f.z_lg[5];
    let c = with_coefs(&f.lg, [0u64, 4, 5, 6, 7].iter().map(|&q| pad_p(pad) * (E::ONE - zi) * eq_rev(zs, q)).collect());
    twin_and_refuse(&f, vec![f.rs.clone(), c], Site::ScReduce);
}

#[test]
fn y2_b_a_term_at_the_wrong_point_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    let f = fixture(MODE_H1K3E);
    let other = pts(99, 12);
    let p = pad_p(&f.z_rs[5..]);
    // z_hi of another claim
    let c = with_coefs(&f.rs, rs_slots().iter().map(|&q| p * eq_p(&other[..2], q)).collect());
    twin_and_refuse(&f, vec![c, f.lg.clone()], Site::ScReduce);
    // z_s of another claim (logit)
    let (zi, pad) = (f.z_lg[5], &f.z_lg[9..]);
    let c = with_coefs(&f.lg, [0u64, 4, 5, 6, 7].iter().map(|&q| pad_p(pad) * (E::ONE - zi) * eq_p(&other[..3], q)).collect());
    twin_and_refuse(&f, vec![f.rs.clone(), c], Site::ScReduce);
    // z_lo from another claim
    let mut c = f.rs.clone();
    c.terms.iter_mut().for_each(|t| t.point = other[..3].to_vec());
    twin_and_refuse(&f, vec![c, f.lg.clone()], Site::ScReduce);
}

#[test]
fn y2_c_r_in_place_of_the_mantissa_u_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    // the committed slots hold r = u 2^-k (k = 3 + v) instead of u
    let edit = |b: &mut Vec<F>| {
        for v in 0..3usize {
            let inv = F::from_canonical(2).unwrap().pow(3 + v as u64).inv();
            for i in 0..8 {
                b[8 * v + i] = b[8 * v + i] * inv;
            }
        }
    };
    let f = fixture_with(MODE_H1K3E, &edit, None);
    let g = fixture(MODE_H1K3E);
    assert_eq!(verify(&g, &honest(&g)), Ok(()), "honest twin (cells hold u)");
    let e = verify(&f, &honest(&f)).expect_err("r instead of u");
    assert_eq!(e.site, Site::ScReduce, "{}", e.why);
}

#[test]
fn y2_d_z_i_in_place_of_one_minus_z_i_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    let f = fixture(MODE_H1K3E);
    let (zi, zs, pad) = (f.z_lg[5], &f.z_lg[6..9], &f.z_lg[9..]);
    let c = with_coefs(&f.lg, [0u64, 4, 5, 6, 7].iter().map(|&q| pad_p(pad) * zi * eq_p(zs, q)).collect());
    twin_and_refuse(&f, vec![f.rs.clone(), c], Site::ScReduce);
}

#[test]
fn y2_e_a_pad_count_that_does_not_match_the_shape_is_refused_by_name() {
    // E-12: 4 at PE(1, 128, 1), 0 at PE(1, 128, 16) and PE(1, 4096, 16)
    assert_eq!(
        [(1, 128, 1), (1, 128, 16), (1, 4096, 16)].map(|s| n_pad_vars_rowscale(s).unwrap()),
        [4, 0, 0]
    );
    assert_eq!(n_pad_vars_rowscale((1, 128, 2)), None, "no mode 7 at this layout");
    for (shape, nrow, ns) in [((1u32, 128u32, 1u32), 7usize, 2usize), ((1, 128, 16), 7, 6), ((1, 4096, 16), 12, 6)] {
        let want = n_pad_vars_rowscale(shape).unwrap() as usize;
        assert!(rowscale_claim(shape, &pts(5, nrow + ns + want), E::ONE).is_ok(), "{shape:?} honest twin");
        for bad in [want + 1, want + 2, 4 - want] {
            let e = rowscale_claim(shape, &pts(5, nrow + ns + bad), E::ONE).unwrap_err();
            assert_eq!((e.site, e.why.starts_with(NAME_C2_ARITY)), (Site::Input, true), "{shape:?} pad {bad}");
        }
        assert!(logit_claim(shape, &pts(5, 17 + 1 + 3), E::ONE).is_ok(), "{shape:?} logit honest twin");
        assert!(logit_claim(shape, &pts(5, 17 + 1 + 3 + 1), E::ONE).is_err(), "{shape:?} logit pad 1");
    }
    // pad count 4 at 1x128x1 given 0 pad coordinates: refused
    assert!(rowscale_claim((1, 128, 1), &pts(5, 9), E::ONE).is_err());
}

#[test]
fn y2_f_a_random_pad_half_in_place_of_the_filler_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    // the port message with RANDOM pad-half entries (not ones): the verifier's
    // y from it breaks rule 1, whose c0 assumes the ones filler
    let u = u_data();
    let mut m = rs_message(&u);
    for (x, v) in m.iter_mut().enumerate() {
        if x >= 8 * 4 {
            *v = E::from_base(fs(321, 1 << 7)[x]);
        }
    }
    let f = fixture_with(MODE_H1K3E, &|_| {}, Some(m));
    let g = fixture(MODE_H1K3E);
    assert_eq!(verify(&g, &honest(&g)), Ok(()), "honest twin (ones filler)");
    let e = verify(&f, &honest(&f)).expect_err("random pad half");
    assert_eq!(e.site, Site::ScReduce, "{}", e.why);
}

#[test]
fn y2_g_a_term_on_the_c2_prime_pad_slot_is_refused_for_both_claims() {
    let _s = kill::off_rule(Rule::Scope);
    let f = fixture(MODE_H1K3E);
    for which in 0..2 {
        let mut a = honest(&f);
        a[which].terms.push(term(ORACLE_BOUNDARY, 16384 + 8, 3));
        assert_eq!(verify(&f, &honest(&f)), Ok(()), "honest twin");
        let e = verify(&f, &a).unwrap_err();
        assert_eq!((e.site, e.why.as_str()), (Site::Input, "claim on the pad slot"), "claim {which}");
    }
}

#[test]
fn y2_h_the_value_read_from_the_proof_in_place_of_computed_is_refused() {
    let _s = kill::off_rule(Rule::Scope);
    // the prover commits a lie in rowscale_vec_0 (cell + 1): its own claim
    // value (read from the proof) fits its cells; the verifier's value is
    // computed from its own y, so the lie is refused
    let f = fixture_with(MODE_H1K3E, &|b| b[0] = b[0] + F::ONE, None);
    let e = verify(&f, &honest(&f)).expect_err("computed value");
    assert_eq!(e.site, Site::ScReduce, "{}", e.why);
    // the mutant (value read from the proof, here the prover's own list) accepts
    assert_eq!(verify(&f, &f.pr.lin), Ok(()), "kill: reading y - c0 from the proof accepts the lie");
    let g = fixture(MODE_H1K3E);
    assert_eq!(verify(&g, &honest(&g)), Ok(()), "honest twin");
}

#[test]
fn y4_n_pad_vars_equals_the_ports_own_derivation_at_the_3_registered_layouts() {
    use crate::committed_logit_row::LogitRowDims;
    use crate::committed_rowscale::{n_pad_vars, n_slot_vars};
    use crate::hash_pcs::HIDING_PCS_QUERIES;
    for (shape, want) in [((1u32, 128u32, 1u32), 4u32), ((1, 128, 16), 0), ((1, 4096, 16), 0)] {
        let n_row = (32 - (shape.1 - 1).leading_zeros()) as usize;
        let port = n_pad_vars(n_row + n_slot_vars(shape.2 as usize), HIDING_PCS_QUERIES, true) as u32;
        assert_eq!(port, want, "{shape:?}: the port derives {port}");
        assert_eq!(n_pad_vars_rowscale(shape), Some(port), "{shape:?} row scales");
        let lg = LogitRowDims::new(17, 1, HIDING_PCS_QUERIES, true).n_pad_vars as u32;
        assert_eq!((lg, n_pad_vars_logit(shape)), (0, Some(lg)), "{shape:?} logit row");
    }
}
