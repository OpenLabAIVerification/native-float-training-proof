//! Tests and the KAT text of the D1 mlp.h form B1 reference (b1.rs).
//! `D1_KAT_B1_OUT=<path>` writes the text; the pin is checked without it.

use super::b1::*;
use super::epilogue::E2;
use super::v14::E3;
use super::*;
use std::fmt::Write as _;

pub(super) const OCP: CastSpec = CastSpec::OCP448;

pub(super) fn sh(x: i128) -> String {
    if x < 0 { format!("-0x{:x}", -x) } else { format!("0x{x:x}") }
}

pub(super) fn eh<E: Ext>(e: E) -> String {
    e.coords().iter().map(|c| format!("0x{c:016x}")).collect::<Vec<_>>().join(":")
}

pub(super) fn lh(v: &[u64]) -> String {
    v.iter().map(|x| format!("0x{x:x}")).collect::<Vec<_>>().join(",")
}

// ---------------------------------------------------------------------------
// Instances (cell x = block * 2^n_c + i).

pub(super) struct Inst {
    pub(super) name: &'static str,
    pub(super) n_c: usize,
    pub(super) w: Vec<i128>,
}

pub(super) fn blocks(n_c: usize, bl: &[Vec<i128>]) -> Vec<i128> {
    bl.iter().flat_map(|b| (0..1usize << n_c).map(|i| b.get(i).copied().unwrap_or(0))).collect()
}

/// 8 blocks of 4 cells: 2 blocks at F = 38, 2 at F_lo = 25, a tie inside
/// block 4, a zero cell in blocks 5 to 7, negative and top-edge maxima.
pub(super) fn ties() -> Inst {
    let w = blocks(
        2,
        &[
            vec![448 << 38, 300 << 36, 7, 0],
            vec![-((224 << 38) + 1), 12345, -6, 0],
            vec![300 << 25, -5, 2, 0],
            vec![-((224 << 25) + 1), 77, 5, 0],
            vec![300 << 30, 300 << 30, -(100 << 30), 3],
            vec![-((400 << 33) + 12345), 1 << 31, 99, 0],
            vec![300 << 27, 4, -4, 0],
            vec![300 << 29, 1, 0, 0],
        ],
    );
    Inst { name: "TIES", n_c: 2, w }
}

/// Honest edges: f_b = 10 at both ends of its fiber, 53 at both ends, a
/// maximum of exactly 224 << 11 (= 448 << 10, so f_b = 10).
pub(super) fn edges() -> Inst {
    let w = blocks(
        2,
        &[
            vec![(224 << 10) + 1, 5, -3, 0],
            vec![-(448 << 10), 17, 0, 0],
            vec![448 << 53, -1, 2, 0],
            vec![-((224 << 53) + 1), 9, 9, 0],
            vec![224 << 11, 224 << 11, 1, 0],
            vec![-(224 << 11), 0, 0, 0],
            vec![(224 << 12) + 1, 0, 0, 0],
            vec![5000, -((448 << 9) + 1000), 1 << 12, 4],
        ],
    );
    Inst { name: "EDGE", n_c: 2, w }
}

/// Every block at one frac: F = F_lo.
pub(super) fn same() -> Inst {
    let w = blocks(2, &(0..4).map(|b| vec![300 << 20, -(b as i128) - 1, 0, 3]).collect::<Vec<_>>());
    Inst { name: "SAME", n_c: 2, w }
}

/// The RSND toy's `base_instance` (check_b1_hpay.py) at (n_c, n_b).
pub(super) fn toy(n_c: usize, n_b: usize) -> Inst {
    let mut bl: Vec<Vec<i128>> = vec![
        vec![448 << 38, 300 << 36, 7, 0],
        vec![300 << 30, 300 << 30, -(100 << 30), 3],
        vec![-((224 << 25) + 1), 12345, -6, 1 << 20],
        vec![-((400 << 33) + 12345), 1 << 31, 99, -1],
    ];
    for b in 4..1usize << n_b {
        bl.push(vec![300 << (27 + b % 9), -5, 2, 0]);
    }
    let nc = 1usize << n_c;
    let w = bl
        .iter()
        .flat_map(|b| {
            let mut v = b.clone();
            v.extend([5, -9, 11, 0].iter().cycle().take(nc.saturating_sub(4)));
            v.truncate(nc);
            v
        })
        .collect();
    let name = match (n_c, n_b) {
        (2, 2) => "TOY22",
        (2, 3) => "TOY23",
        _ => "TOY33",
    };
    Inst { name, n_c, w }
}

pub(super) fn all_honest() -> Vec<Inst> {
    vec![ties(), edges(), same(), toy(2, 2), toy(2, 3), toy(3, 3)]
}

// ---------------------------------------------------------------------------
// Honest build.

#[test]
fn honest_builds_pass_the_relation() {
    for i in all_honest() {
        let wit = build(OCP, i.n_c, &i.w).unwrap_or_else(|e| panic!("{}: {e:?}", i.name));
        assert_eq!(check_relation(&wit.cols), Ok(()), "{}", i.name);
        assert_eq!(check_pow(&wit.cols, &wit.idx), Ok(()), "{}", i.name);
        let (lo, hi) = (*wit.fb.iter().min().unwrap(), *wit.fb.iter().max().unwrap());
        assert_eq!((wit.cols.f_lo, wit.cols.f), (lo, hi));
        // every cell's index sits in a live segment and its code is the cast
        for (x, &ix) in wit.idx.iter().enumerate() {
            assert!(ix >> 8 <= hi - lo);
            assert_eq!(ix & 255, wit.codes[x] as u32);
        }
    }
}

#[test]
fn block_fracs_at_the_edges() {
    let b = build(OCP, 2, &edges().w).unwrap();
    assert_eq!(b.fb, vec![10, 10, 53, 53, 10, 10, 12, 10]);
    assert_eq!((b.cols.f_lo, b.cols.f), (10, 53));
    let t = build(OCP, 2, &ties().w).unwrap();
    assert_eq!(t.fb, vec![38, 38, 25, 25, 30, 33, 27, 29]);
    assert_eq!(t.xstar[4], 0, "a tie takes the first maximum");
    let s = build(OCP, 2, &same().w).unwrap();
    assert_eq!((s.cols.f_lo, s.cols.f), (20, 20));
    assert_eq!(opf(448 << 10), 10);
    assert_eq!(opf((448 << 10) + 1), 11);
    assert_eq!(opf(224 << 11), 10);
    assert_eq!(opf((224 << 10) + 1), 10);
    assert_eq!(opf(224 << 10), 9);
    assert_eq!(opf(0), 0);
}

#[test]
fn refusals_by_name() {
    let low = build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![0, 0, 0, 0]])).unwrap_err();
    assert_eq!(low, B1Refuse::BlockFracBelow10 { block: 1 });
    assert_eq!(low.name(), "mlp.h block frac below 10");
    let at9 = build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![448 << 9]])).unwrap_err();
    assert_eq!(at9.name(), NAME_BLOCK_LOW);
    let hi = build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![(448 << 53) + 1]])).unwrap_err();
    assert_eq!(hi, B1Refuse::FracOutside);
    assert_eq!(hi.name(), "mlp.h frac F outside [10, 53]");
    assert_eq!(screen(40, 30).unwrap_err().name(), "mlp.h frac range inverted");
    assert_eq!(screen(9, 20).unwrap_err().name(), NAME_BLOCK_LOW);
    assert_eq!(screen(20, 54).unwrap_err().name(), NAME_F_OUT);
    assert_eq!(screen(9, 54).unwrap_err().name(), NAME_BLOCK_LOW);
    assert_eq!(screen(10, 53), Ok(()));
    assert_eq!(screen(20, 20), Ok(()));
}

// ---------------------------------------------------------------------------
// POW and the table.

pub(super) fn pt3(seed: u64, n: usize) -> Vec<E3> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut c = [0u64; 3];
            for x in c.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = (s >> 3) % P;
            }
            E3(c)
        })
        .collect()
}

#[test]
fn pow_closed_form_equals_direct() {
    for f_lo in [10u32, 25, 53] {
        let z = pt3(f_lo as u64, 16);
        assert_eq!(pow_mle_direct(f_lo, &z), pow_mle_closed(f_lo, &z));
        let z2: Vec<E2> = z.iter().map(|e| E2([e.0[0], e.0[1]])).collect();
        assert_eq!(pow_mle_direct(f_lo, &z2), pow_mle_closed(f_lo, &z2));
    }
    // 2 has order 192 mod p: segments j and j + 192 hold the same value
    assert_eq!(pow_row(10, 0), pow_row(10, 192 * 256));
    assert_ne!(pow_row(10, 0), pow_row(10, 191 * 256));
    assert_eq!(pow_mod_pub(192), 1);
    assert_eq!(pow_mod_pub(96), P - 1);
}

fn pow_mod_pub(e: u32) -> u64 {
    pow2(e)
}

#[test]
fn contiguous_table_closed_equals_direct() {
    let i = ties();
    let w = build(OCP, i.n_c, &i.w).unwrap();
    let tab = h_table(OCP, w.cols.f_lo, w.cols.f);
    let z = pt3(7, 16);
    let (d, c) = (tab.direct(&z), tab.closed(&z));
    assert_eq!(d[..3], c[..3], "VAL, LO, HI");
    // rows beyond the last sub-table are empty: VAL 0, LO 1, HI 0
    let live = 256 * (w.cols.f - w.cols.f_lo + 1) as usize;
    assert!(tab.rows[live..].iter().all(|r| *r == TableRow::EMPTY));
}

#[test]
fn ls_pow_tie_at_a_point() {
    // sum_x eq(rho, x) POW[I(x)] = t~(rho_hi): cells of a block share t_b
    for i in all_honest() {
        let w = build(OCP, i.n_c, &i.w).unwrap();
        let n_h = w.cols.n_c + w.cols.n_b;
        let rho = pt3(3, n_h);
        let eq = eq_table(&rho);
        let lhs = w.idx.iter().enumerate().fold(E3::ZERO, |a, (x, &ix)| a.add(eq[x].scale(pow_row(w.cols.f_lo, ix as usize))));
        assert_eq!(lhs, mle_base(&w.cols.t, &rho[w.cols.n_c..]), "{}", i.name);
    }
}

// ---------------------------------------------------------------------------
// The DS.

pub(super) fn chal<E: Ext>(seed: u64) -> impl FnMut(&[E; 3]) -> E {
    let mut n = 0u64;
    move |s: &[E; 3]| {
        n += 1;
        let h = s[0].coords()[0] ^ s[1].coords()[0].rotate_left(7) ^ s[2].coords()[0].rotate_left(13);
        let x = (h ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ n.wrapping_mul(0xD1B5_4A32_D192_ED03)) % P;
        E::from_coords(&(0..E::K as u64).map(|k| (x.wrapping_add(k * 12345)) % P).collect::<Vec<_>>())
    }
}

pub(super) fn lam_of<E: Ext>(seed: u64) -> [E; N_TERMS] {
    let z: Vec<E3> = pt3(seed, N_TERMS * 3);
    std::array::from_fn(|i| E::from_coords(&z[i].coords()[..E::K]))
}

pub(super) fn pubs_of<E: Ext>(c: &B1Cols, seed: u64) -> B1Pub<E> {
    let z = pt3(seed, (c.n_c + c.n_b) * 3);
    let zeta = (0..c.n_c + c.n_b).map(|i| E::from_coords(&z[i].coords()[..E::K])).collect();
    B1Pub { n_c: c.n_c, n_b: c.n_b, zeta, f: c.f, f_lo: c.f_lo }
}

fn honest_ds<E: Ext>() {
    for i in all_honest() {
        let wit = build(OCP, i.n_c, &i.w).unwrap();
        let c = &wit.cols;
        let (p, lam) = (pubs_of::<E>(c, 11), lam_of::<E>(5));
        let a = ds_prove_naive(&p, c, &lam, None, &mut chal::<E>(1));
        let b = ds_prove(&p, c, &lam, &mut chal::<E>(1));
        assert_eq!(a, b, "{}: structured prover = direct prover", i.name);
        assert_eq!(a.first_bad_round(), None, "{}", i.name);
        let sent: Vec<[E; 3]> = (0..a.evals.len()).map(|j| a.sent(j)).collect();
        assert_eq!(ds_verify(&p, &lam, &sent, &a.rho, &a.finals), Ok(()), "{}", i.name);
        // the block-column finals are MLEs at rho_hi; OH and w at rho
        let hi = &a.rho[c.n_c..];
        assert_eq!(a.finals[0], mle_base(&c.oh, &a.rho));
        assert_eq!(a.finals[1], mle_base(&c.w, &a.rho));
        assert_eq!(a.finals[2], mle_base(&c.sig, hi));
        assert_eq!(a.finals[4], mle_base(&c.t, hi));
        assert_eq!(a.finals[9], mle_base(&c.p_lo, hi));
        // a wrong challenge or a wrong final is refused
        let mut bad = a.finals;
        bad[3] = bad[3].add(E::one());
        assert_eq!(ds_verify(&p, &lam, &sent, &a.rho, &bad), Err(DsFail::Final));
    }
}

#[test]
fn honest_ds_k2() {
    honest_ds::<E2>();
}

#[test]
fn honest_ds_k3() {
    honest_ds::<E3>();
}

#[test]
fn structured_prover_at_a_larger_shape() {
    // n_c = 4, n_b = 5: random-looking cells, honest build
    let mut s = 99u64;
    let w: Vec<i128> = (0..1usize << 9)
        .map(|x| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = ((s >> 20) % 1000) as i128 + 1;
            let sh = 10 + (x >> 4) % 20;
            let v = (300i128 << sh) * m / 1000 + (x as i128 % 7);
            if s & 1 == 0 { -v } else { v }
        })
        .collect();
    let wit = build(OCP, 4, &w).unwrap();
    let c = &wit.cols;
    assert_eq!(check_relation(c), Ok(()));
    let (p, lam) = (pubs_of::<E3>(c, 21), lam_of::<E3>(9));
    let a = ds_prove_naive(&p, c, &lam, None, &mut chal::<E3>(2));
    let b = ds_prove(&p, c, &lam, &mut chal::<E3>(2));
    assert_eq!(a, b);
    assert_eq!(a.first_bad_round(), None);
}

#[test]
fn structured_prover_at_the_production_block_size() {
    // n_c = 7 (128 cells per block as at 1x4096x16), n_b = 6
    let mut s = 5u64;
    let w: Vec<i128> = (0..1usize << 13)
        .map(|x| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (300i128 << (10 + (x >> 7) % 40)) * (((s >> 33) % 700) as i128 + 300) / 1000;
            if s & 2 == 0 { -v } else { v }
        })
        .collect();
    let wit = build(OCP, 7, &w).unwrap();
    assert_eq!(check_relation(&wit.cols), Ok(()));
    let (p, lam) = (pubs_of::<E3>(&wit.cols, 61), lam_of::<E3>(19));
    let a = ds_prove_naive(&p, &wit.cols, &lam, None, &mut chal::<E3>(5));
    assert_eq!(a, ds_prove(&p, &wit.cols, &lam, &mut chal::<E3>(5)));
    assert_eq!(a.first_bad_round(), None);
}

/// `sum_x G(x)` with only term `i` weighted (lambda = e_i) minus its claim:
/// non-zero iff the columns break the relation of that term.
fn term_residual(c: &B1Cols, i: usize, zeta: &[E3]) -> E3 {
    let mut lam = [E3::ZERO; N_TERMS];
    lam[i] = E3::ONE;
    let n_h = c.n_c + c.n_b;
    let (e1, h) = (eq_table(zeta), eq_table(&zeta[c.n_c..]));
    let cc = c_of(c.n_c);
    let mut s = E3::ZERO;
    for x in 0..1usize << n_h {
        let b = x >> c.n_c;
        let b1 = |v: &[u64]| E3::from_base(v[b]);
        let a = [
            E3::from_base(c.oh[x]),
            E3::from_base(c.w[x]),
            b1(&c.sig),
            b1(&c.v),
            b1(&c.t),
            b1(&c.l0),
            b1(&c.l1),
            b1(&c.l2),
            b1(&c.p_hi),
            b1(&c.p_lo),
        ];
        s = s.add(summand(&lam, cc, e1[x], h[x >> c.n_c], &a, None));
    }
    s.sub(claim_of(&lam, c.f, c.f_lo))
}

/// The 11 single-term violations on `ties()`: (description, expected
/// relation failure, columns).
pub(super) fn bad_cases() -> Vec<(String, RelFail, B1Cols)> {
    let i = ties();
    let h = build(OCP, 2, &i.w).unwrap().cols.clone();
    let nc = 4usize;
    let mut out = Vec::new();
    // 1: OH = 2 and -1 on the 2 equal maxima of block 4 (sum and OH w stay)
    let mut c = h.clone();
    (c.oh[4 * nc], c.oh[4 * nc + 1]) = (2, P - 1);
    out.push(("OH 2 and -1 on the tied maxima of block 4".into(), RelFail::Z1 { cell: 4 * nc }, c));
    // 2: a 2nd pointer on a zero cell of block 5 (sum 2, OH w unchanged)
    let mut c = h.clone();
    c.oh[5 * nc + 3] = 1;
    out.push(("OH also 1 at the zero cell of block 5".into(), RelFail::Z2 { block: 5 }, c));
    // 3: v moved by +1, leg limb moved with it
    let mut c = h.clone();
c.v[6] = add_mod(c.v[6], 1);
    let l = leg_limbs(76 << 27);
    (c.l0[6], c.l1[6], c.l2[6]) = (l[0], l[1], l[2]);
    out.push(("v of block 6 plus 1, leg plus 1".into(), RelFail::Z3 { block: 6 }, c));
    // 4: s_b = 2 (sig = -1/2) at block 7, leg 2 v - 224 t - 1
    let mut c = h.clone();
    c.sig[7] = (P - 1) / 2;
    let leg = 2 * (300u64 << 29) - (224u64 << 29) - 1;
    let l = leg_limbs(leg);
    (c.l0[7], c.l1[7], c.l2[7]) = (l[0], l[1], l[2]);
    out.push(("sig of block 7 = -1/2 (s_b = 2), leg 2v - 224t - 1".into(), RelFail::Z4 { block: 7 }, c));
    // 5: l2 plus 1 at block 1
    let mut c = h.clone();
    c.l2[1] += 1;
    out.push(("l2 of block 1 plus 1".into(), RelFail::Z5 { block: 1 }, c));
    // 6: P_hi = 2 and -1 on the 2 blocks at F
    let mut c = h.clone();
    (c.p_hi[0], c.p_hi[1]) = (2, P - 1);
    out.push(("P_hi = 2 and -1 on blocks 0, 1 (both f = F)".into(), RelFail::Z6Hi { block: 0 }, c));
    // 7: P_lo = 2 and -1 on the 2 blocks at F_lo
    let mut c = h.clone();
    (c.p_lo[2], c.p_lo[3]) = (2, P - 1);
    out.push(("P_lo = 2 and -1 on blocks 2, 3 (both f = F_lo)".into(), RelFail::Z6Lo { block: 2 }, c));
    // 8: P_hi = 1 on both F blocks, claimed F + 1
    let mut c = h.clone();
    (c.p_hi[0], c.p_hi[1], c.f) = (1, 1, h.f + 1);
    out.push(("P_hi = 1 on blocks 0, 1, claimed F = 39".into(), RelFail::S1, c));
    // 9: P_hi on a block at f = 33 only
    let mut c = h.clone();
    (c.p_hi[0], c.p_hi[5]) = (0, 1);
    out.push(("P_hi = 1 on block 5 (f = 33) only".into(), RelFail::S2, c));
    // 10: P_lo = 1 on both F_lo blocks, claimed F_lo + 1
    let mut c = h.clone();
    (c.p_lo[2], c.p_lo[3], c.f_lo) = (1, 1, h.f_lo + 1);
    out.push(("P_lo = 1 on blocks 2, 3, claimed F_lo = 26".into(), RelFail::S3, c));
    // 11: P_lo on a block at f = 27 only
    let mut c = h.clone();
    (c.p_lo[2], c.p_lo[6]) = (0, 1);
    out.push(("P_lo = 1 on block 6 (f = 27) only".into(), RelFail::S4, c));
    out
}

#[test]
fn each_term_violated_alone_fails() {
    let h = build(OCP, 2, &ties().w).unwrap().cols.clone();
    let zeta = pt3(31, 5);
    let hon: Vec<E3> = (0..N_TERMS).map(|i| term_residual(&h, i, &zeta)).collect();
    assert!(hon.iter().all(|e| e.is_zero()), "honest: every term balances");
    for (i, (desc, fail, c)) in bad_cases().into_iter().enumerate() {
        // the relation names the failure
        let rf = check_relation(&c);
        match (&rf, &fail) {
            (Err(RelFail::Z1 { .. }), RelFail::Z1 { .. }) => {}
            (a, b) => assert_eq!(a, &Err(b.clone()), "{desc}"),
        }
        // exactly term i + 1 has a non-zero residual
        for t in 0..N_TERMS {
            let r = term_residual(&c, t, &zeta);
            assert_eq!(r.is_zero(), t != i, "{desc}: term {} residual", t + 1);
        }
        // the DS with all terms on refuses; the honest-continuation prover
        // already breaks the round sum at round 0
        let (p, lam) = (pubs_of::<E3>(&c, 41), lam_of::<E3>(13));
        let a = ds_prove(&p, &c, &lam, &mut chal::<E3>(3));
        assert_eq!(a, ds_prove_naive(&p, &c, &lam, None, &mut chal::<E3>(3)), "{desc}");
        assert_eq!(a.first_bad_round(), Some(0), "{desc}");
        let sent: Vec<[E3; 3]> = (0..a.evals.len()).map(|j| a.sent(j)).collect();
        assert_eq!(ds_verify(&p, &lam, &sent, &a.rho, &a.finals), Err(DsFail::Final), "{desc}");
        // lambda_i = 0 on both sides: the same witness is accepted
        let mut l0 = lam;
        l0[i] = E3::ZERO;
        let a0 = ds_prove(&p, &c, &l0, &mut chal::<E3>(3));
        let s0: Vec<[E3; 3]> = (0..a0.evals.len()).map(|j| a0.sent(j)).collect();
        assert_eq!(a0.first_bad_round(), None, "{desc}: only term {} guards it", i + 1);
        assert_eq!(ds_verify(&p, &l0, &s0, &a0.rho, &a0.finals), Ok(()), "{desc}");
        // k = 2 as well
        let (p2, lam2) = (pubs_of::<E2>(&c, 41), lam_of::<E2>(13));
        let a2 = ds_prove(&p2, &c, &lam2, &mut chal::<E2>(3));
        assert_eq!(a2.first_bad_round(), Some(0), "{desc} (k = 2)");
    }
}

#[test]
fn each_term_formula_mutant_fails() {
    // the prover's term i + 1 is off by 1 on an honest witness: the sum of
    // that term is no longer what the claim says
    let h = build(OCP, 2, &ties().w).unwrap().cols.clone();
    let (p, lam) = (pubs_of::<E3>(&h, 51), lam_of::<E3>(17));
    for i in 0..N_TERMS {
        let a = ds_prove_naive(&p, &h, &lam, Some(i), &mut chal::<E3>(4));
        assert_eq!(a.first_bad_round(), Some(0), "term {}", i + 1);
        let sent: Vec<[E3; 3]> = (0..a.evals.len()).map(|j| a.sent(j)).collect();
        assert_eq!(ds_verify(&p, &lam, &sent, &a.rho, &a.finals), Err(DsFail::Final), "term {}", i + 1);
    }
}

#[test]
fn honest_leg_range_and_limbs() {
    for i in all_honest() {
        let w = build(OCP, i.n_c, &i.w).unwrap();
        let c = &w.cols;
        for b in 0..1usize << c.n_b {
            assert!(c.l0[b] < 1 << 24 && c.l1[b] < 1 << 24 && c.l2[b] < 1 << 14);
            let leg = c.l0[b] + (c.l1[b] << 24) + (c.l2[b] << 48);
            let m = w.wi[b * (1 << c.n_c) + w.xstar[b]].unsigned_abs();
            assert_eq!(leg as u128, m - (224u128 << w.fb[b]) - 1);
            assert!((leg as u128) < 224u128 << w.fb[b]);
        }
    }
}

// ---------------------------------------------------------------------------
// The KAT text.

fn transcript_lines<E: Ext>(out: &mut String, case: &str, label: &str, c: &B1Cols, term_off: Option<usize>) {
    let sc = run_scripted::<E>(label, c, term_off);
    let _ = writeln!(out, "TRANSCRIPT {case} k={} label={label} field_id=0x{:08x}", E::K, E::FIELD_ID);
    for (j, z) in sc.pubs.zeta.iter().enumerate() {
        let _ = writeln!(out, "ZETA {case} {j} {}", eh(*z));
    }
    for (j, l) in sc.lam.iter().enumerate() {
        let _ = writeln!(out, "LAMBDA {case} {} {}", j + 1, eh(*l));
    }
    let _ = writeln!(out, "CLAIM {case} {}", eh(sc.proof.claim));
    for (j, s) in sc.proof.evals.iter().enumerate() {
        let _ = writeln!(
            out,
            "ROUND {case} {j} s0={} s1={} s2={} s3={} rho={}",
            eh(s[0]),
            eh(s[1]),
            eh(s[2]),
            eh(s[3]),
            eh(sc.proof.rho[j])
        );
    }
    for (k, n) in ATOM_NAMES.iter().enumerate() {
        let _ = writeln!(out, "FINAL {case} {n} {}", eh(sc.proof.finals[k]));
    }
    let _ = writeln!(out, "DIGEST {case} 0x{}", sc.digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let sent: Vec<[E; 3]> = (0..sc.proof.evals.len()).map(|j| sc.proof.sent(j)).collect();
    let ok = ds_verify(&sc.pubs, &sc.lam, &sent, &sc.proof.rho, &sc.proof.finals).is_ok();
    let _ = writeln!(out, "VERDICT {case} {}", if ok { "ACCEPT" } else { "REJECT CastFinal" });
}

pub(super) fn case_lines(out: &mut String, i: &Inst) {
    let w = build(OCP, i.n_c, &i.w).unwrap();
    let c = &w.cols;
    let n = i.name;
    let _ = writeln!(out, "CASE {n} n_c={} n_b={} F_lo={} F={} cells={}", c.n_c, c.n_b, c.f_lo, c.f, i.w.len());
    for b in 0..1usize << c.n_b {
        let nc = 1usize << c.n_c;
        let r = b * nc..(b + 1) * nc;
        let _ = writeln!(out, "W {n} {b} {}", i.w[r.clone()].iter().map(|&x| sh(x)).collect::<Vec<_>>().join(","));
        let _ = writeln!(out, "CODE {n} {b} {}", w.codes[r.clone()].iter().map(|c| format!("0x{c:02x}")).collect::<Vec<_>>().join(","));
        let _ = writeln!(out, "IDX {n} {b} {}", w.idx[r].iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(","));
    }
    let _ = writeln!(out, "FB {n} {}", w.fb.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    let _ = writeln!(out, "XSTAR {n} {}", w.xstar.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    for (name, col) in [
        ("OH", &c.oh),
        ("SIG", &c.sig),
        ("V", &c.v),
        ("T", &c.t),
        ("L0", &c.l0),
        ("L1", &c.l1),
        ("L2", &c.l2),
        ("PHI", &c.p_hi),
        ("PLO", &c.p_lo),
    ] {
        let _ = writeln!(out, "COL {n} {name} {}", lh(col));
    }
    let _ = writeln!(out, "RELATION {n} {:?} POW_TIE {:?}", check_relation(c), check_pow(c, &w.idx));
}

pub fn kat_text() -> String {
    let mut o = String::new();
    o.push_str(
        "# D1 KATs, mlp.h form B1 at statement version 4 (v1.4.4 rows B1-T1..T16; RSND/p_b1_hpay.txt rev 2).\n\
# Written by cast_exact_ref::tests_b1::kat_text; oracle: check_b1_kat.py (Python big ints, own E2/E3).\n\
# Integers W: signed hex. Columns: hex u64 lists, p = 2^64 - 2^32 + 1; sig, v, t, l0, l1, l2, P_hi, P_lo have 1 entry\n\
# per block, OH and W 1 entry per cell. Cell x = block * 2^n_c + i, i = the in-block cell (low variables).\n\
# E2 = GF(p)[X]/(X^2 - 7), E3 = GF(p)[X]/(X^3 - 7): coordinates c0:c1[:c2] as hex u64, coordinate 0 first.\n\
# Points: variable 0 first (lowest index bit); the n_c cell variables come first, then the n_b block variables.\n\
# Honest witness (11.3 (e3)): f_b = least f >= 0 with max|W| <= 448 2^f; x*_b = the FIRST maximum of |W| in the block;\n\
#   OH = 1 at x*_b; sig_b = [W(x*_b) < 0]; v_b = W(x*_b) mod p; t_b = 2^f_b;\n\
#   leg_b = |W(x*_b)| - 224 t_b - 1 = l0 + 2^24 l1 + 2^48 l2 (24, 24, 14 bits); P_hi = 1 at the FIRST block with f_b = F,\n\
#   P_lo = 1 at the FIRST block with f_b = F_lo; I(x) = 256 (f_b - F_lo) + code(W(x) at f_b); code: OCP E4M3 EVEN.\n\
# POW[i] = 2^(F_lo + (i >> 8)) mod p on every row of the 2^16 table.\n\
# DS (11.3 (e5)), B1 terms only (the cast's delta_t terms add linearly; cast part not in this file):\n\
#   G(x) = eq(zeta,x) l1 OH (OH-1) + eq(zeta_hi,x_hi) [ l2 (OH-c) + l3 (OH w - c v) + c ( l4 sig (sig-1)\n\
#     + l5 ((1-2 sig) v - 224 t - 1 - l0 - 2^24 l1 - 2^48 l2) + l6 P_hi (P_hi-1) + l7 P_lo (P_lo-1) ) ]\n\
#     + c ( l8 P_hi + l9 P_hi t + l10 P_lo + l11 P_lo t ),   c = 2^-n_c; claim = l8 + l9 2^F + l10 + l11 2^F_lo.\n\
#   (the terms are numbered l1..l11 as in 11.3 (e5); a per-block column at cell x is its value at x_hi).\n\
#   Round j binds variable j (low first); round form (b): the prover SENDS s(0), s(2), s(3); s(1) = claim_j - s(0)\n\
#   is listed in ROUND lines as s1 only to help a check. rho_j = the challenge of round j.\n\
#   FINAL order: OH, w (both at rho), sig, v, t, l0, l1, l2, P_hi, P_lo (at rho_hi = rho[n_c..]).\n\
#   The spec text lists w before OH in the full DS atom order; this file uses the D2 b1.rs slice order (OH first).\n\
#   Final check: G at (eq(zeta, rho), eq(zeta_hi, rho_hi), FINAL) = the value after the last round.\n\
# Transcript: D1 fs.rs Chain init(label, policy 0, field_id, 32 zero bytes); ZETA = n_h squeezes under tag d1/zeta (test\n\
#   only); LAMBDA = 11 squeezes under cast/hb1 (each its own, K coordinates); per round absorb sc/round of the 3 sent\n\
#   E values (K u64 LE each), squeeze sc/ch; then absorb sc/finals of the 10 FINAL values. DIGEST = chain state after\n\
#   that. If your chain differs, use the explicit ZETA, LAMBDA and RHO values.\n\
# BAD cases: the honest TIES columns with the listed deltas; exactly 1 of the 11 terms is violated (BAD i = term i).\n\
#   The honest-continuation prover's round 0 already has s0 + s1 != claim; the verifier rejects at CastFinal.\n\
# REFUSE: prover or screen refusals by name (11.3 (e1)).\n",
    );
    for i in all_honest() {
        case_lines(&mut o, &i);
        let w = build(OCP, i.n_c, &i.w).unwrap();
        transcript_lines::<E3>(&mut o, i.name, &format!("d1-b1-kat/{}/k3", i.name), &w.cols, None);
        if i.name == "TIES" || i.name == "TOY22" {
            let name = format!("{}_K2", i.name);
            transcript_lines::<E2>(&mut o, &name, &format!("d1-b1-kat/{}/k2", i.name), &w.cols, None);
        }
        // LS tie and the POW closed form at a point
        let n_h = w.cols.n_c + w.cols.n_b;
        let rho = pt3(77, n_h);
        let eq = eq_table(&rho);
        let ip = w.idx.iter().enumerate().fold(E3::ZERO, |a, (x, &ix)| a.add(eq[x].scale(pow_row(w.cols.f_lo, ix as usize))));
        let _ = writeln!(o, "POWLS {} rho={} value={}", i.name, rho.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(","), eh(ip));
        let z = pt3(5, 16);
        let tab = h_table(OCP, w.cols.f_lo, w.cols.f);
        let (d, cl) = (tab.direct(&z), tab.closed(&z));
        assert_eq!(d[..3], cl[..3]);
        let _ = writeln!(
            o,
            "HTAB {} z={} VAL={} LO={} HI={} POW={}",
            i.name,
            z.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(","),
            eh(d[0]),
            eh(d[1]),
            eh(d[2]),
            eh(pow_mle_closed(w.cols.f_lo, &z))
        );
        assert_eq!(pow_mle_closed(w.cols.f_lo, &z), pow_mle_direct(w.cols.f_lo, &z));
    }
    for (f_lo, i) in [(10u32, 0usize), (10, 255), (10, 256), (10, 11 * 256 + 3), (10, 192 * 256), (53, 65535)] {
        let _ = writeln!(o, "POW_ROW f_lo={f_lo} i={i} value=0x{:016x}", pow_row(f_lo, i));
    }
    let _ = writeln!(o, "POW_ORDER 2^96 = p - 1 (0x{:016x}); 2^192 = 1; segments j and j + 192 hold the same POW", pow2(96));
    for m in [0u128, 1, 448 << 9, (448 << 9) + 1, 224 << 10, (224 << 10) + 1, 448 << 10, (448 << 10) + 1, 224 << 11, 448u128 << 53, (448u128 << 53) + 1] {
        let _ = writeln!(o, "OPF m=0x{m:x} f={}", opf(m));
    }
    // refusals
    let refs: Vec<(&str, String, &str)> = vec![
        ("ALLZERO", "blocks 0: max 300<<20; block 1: 4 zero cells".into(), NAME_BLOCK_LOW),
        ("MAX_448_9", "block 1 max exactly 448<<9 (f_b = 9)".into(), NAME_BLOCK_LOW),
        ("MAX_ABOVE_53", "block 1 max (448<<53)+1 (f_b = 54)".into(), NAME_F_OUT),
        ("SCREEN_9_20", "F_lo = 9, F = 20".into(), NAME_BLOCK_LOW),
        ("SCREEN_20_54", "F_lo = 20, F = 54".into(), NAME_F_OUT),
        ("SCREEN_40_30", "F_lo = 40, F = 30".into(), NAME_ORDER),
        ("SCREEN_9_54", "F_lo = 9, F = 54 (first screen wins)".into(), NAME_BLOCK_LOW),
    ];
    let got = [
        build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![0; 4]])).unwrap_err().name(),
        build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![448 << 9]])).unwrap_err().name(),
        build(OCP, 2, &blocks(2, &[vec![300 << 20], vec![(448 << 53) + 1]])).unwrap_err().name(),
        screen(9, 20).unwrap_err().name(),
        screen(20, 54).unwrap_err().name(),
        screen(40, 30).unwrap_err().name(),
        screen(9, 54).unwrap_err().name(),
    ];
    for ((n, d, want), g) in refs.iter().zip(got) {
        assert_eq!(*want, g);
        let _ = writeln!(o, "REFUSE {n} {d} -> \"{want}\"");
    }
    let _ = writeln!(o, "REFUSE SIGN_S2 see BAD 4 (sig = -1/2, s_b = 2: relation Z4, DS rejects at CastFinal)");
    // single-term violations
    let h = build(OCP, 2, &ties().w).unwrap().cols.clone();
    for (i, (desc, fail, c)) in bad_cases().into_iter().enumerate() {
        let _ = writeln!(o, "BAD {} base=TIES desc=\"{desc}\" relation={fail:?}", i + 1);
        for (name, a, b) in [
            ("OH", &h.oh, &c.oh),
            ("SIG", &h.sig, &c.sig),
            ("V", &h.v, &c.v),
            ("L0", &h.l0, &c.l0),
            ("L1", &h.l1, &c.l1),
            ("L2", &h.l2, &c.l2),
            ("PHI", &h.p_hi, &c.p_hi),
            ("PLO", &h.p_lo, &c.p_lo),
        ] {
            for k in 0..a.len() {
                if a[k] != b[k] {
                    let _ = writeln!(o, "BAD_DELTA {} {name} {k} 0x{:x}", i + 1, b[k]);
                }
            }
        }
        if (c.f, c.f_lo) != (h.f, h.f_lo) {
            let _ = writeln!(o, "BAD_DELTA {} PUBLIC F={} F_lo={}", i + 1, c.f, c.f_lo);
        }
        transcript_lines::<E3>(&mut o, &format!("BAD{}", i + 1), &format!("d1-b1-kat/BAD{}/k3", i + 1), &c, None);
    }
    o
}

const KAT_B1_HASH: &str = "3575c12d905ee2fc48ea4b4eb2792ff2fa3d903bbf85c23d56d537a98a170fa7";

#[test]
fn kat_file_b1() {
    let k = kat_text();
    if let Ok(path) = std::env::var("D1_KAT_B1_OUT") {
        std::fs::write(path, &k).unwrap();
        return;
    }
    let h = blake3::hash(k.as_bytes()).to_hex().to_string();
    eprintln!("KAT b1 text BLAKE3: {h} ({} lines)", k.lines().count());
    assert_eq!(h, KAT_B1_HASH);
}

#[test]
fn kat_bad_cases_reject_and_honest_accept() {
    let k = kat_text();
    for l in k.lines().filter(|l| l.starts_with("VERDICT ")) {
        let want = if l.starts_with("VERDICT BAD") { "REJECT CastFinal" } else { "ACCEPT" };
        assert!(l.ends_with(want), "{l}");
    }
    assert!(k.lines().filter(|l| l.starts_with("VERDICT BAD")).count() == 11);
}
