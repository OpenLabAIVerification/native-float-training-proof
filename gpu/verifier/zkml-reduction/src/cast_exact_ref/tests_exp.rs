//! Tests of the wide-exp reference: the deployed code as an oracle, the
//! 1.8 constraints, the pushforward identities and the KAT text.

use super::epilogue::{mle_base, E2};
use super::exp::*;
use super::{to_field, P};
use crate::committed_wide_exp as cwe;
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::{Goldilocks as B, Goldilocks2};
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{BigInteger, PrimeField};
use std::fmt::Write as _;
use std::sync::OnceLock;

const ND: usize = 6;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 11
}

fn rand_e(s: &mut u64) -> E2 {
    E2([lcg(s) % P, lcg(s) % P])
}

fn rand_pt(s: &mut u64, n: usize) -> Vec<E2> {
    (0..n).map(|_| rand_e(s)).collect()
}

fn wcfg(c: ExpCfg) -> WideExpConfig {
    WideExpConfig {
        digit_bits: c.digit_bits,
        num_digits: c.num_digits,
        frac_bits: c.frac_bits,
        out_frac_bits: c.out_frac_bits,
    }
}

fn bu(b: B) -> u64 {
    let v = b.into_bigint().to_bytes_le();
    u64::from_le_bytes(v[..8].try_into().unwrap())
}

fn to_c(e: E2) -> Goldilocks2 {
    Goldilocks2::from_coords(&[B::from(e.0[0]), B::from(e.0[1])]).unwrap()
}

fn from_c(c: &Goldilocks2) -> E2 {
    let v = c.coords();
    E2([bu(v[0]), bu(v[1])])
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn u64s_hex(v: &[u64]) -> String {
    hex(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

/// The production attention shape and its TabExp, built once.
fn prod() -> &'static (ExpShape, TabExp) {
    static C: OnceLock<(ExpShape, TabExp)> = OnceLock::new();
    C.get_or_init(|| {
        let cfg = ExpCfg::attention(ND).unwrap();
        let tab = TabExp::build(&ExpTables::build(cfg).unwrap()).unwrap();
        (ExpShape::new(cfg, ND, tab.lb).unwrap(), tab)
    })
}

fn pierre_prod() -> &'static cwe::TabExp {
    static C: OnceLock<cwe::TabExp> = OnceLock::new();
    C.get_or_init(|| cwe::TabExp::new(wcfg(prod().0.cfg)).unwrap())
}

/// A small config: `LB = 8`, so every table side is dense and short.
fn small_cfg() -> ExpCfg {
    ExpCfg { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }
}

fn small() -> (ExpShape, TabExp) {
    let cfg = small_cfg();
    let tab = TabExp::build(&ExpTables::build(cfg).unwrap()).unwrap();
    (ExpShape::new(cfg, 2, tab.lb).unwrap(), tab)
}

/// Every config the deployed tree builds (wide_exp.rs:512-517) plus ours.
fn configs() -> Vec<ExpCfg> {
    let mut v: Vec<ExpCfg> = [2, 4, 6, 8, 10, 12].iter().map(|&nd| ExpCfg::attention(nd).unwrap()).collect();
    for (db, n, f, o) in [(8, 8, 16, 30), (8, 4, 16, 30), (4, 8, 12, 30), (8, 8, 18, 20), (8, 4, 16, 40), (8, 8, 20, 48)] {
        v.push(ExpCfg { digit_bits: db, num_digits: n, frac_bits: f, out_frac_bits: o });
    }
    v.push(small_cfg());
    v
}

/// Raw scores: rows near a base, ties, far keys, masked keys of any sign.
fn scores(sh: &ExpShape, ns: usize, seed: u64) -> Vec<i64> {
    let s = 1usize << ns;
    let lim = (1i64 << (sh.span - 1)) - 1;
    let mut st = seed;
    let mut v = vec![0i64; s * s];
    for i in 0..s {
        let base = (lcg(&mut st) as i64 % (lim / 2)) - lim / 4;
        for j in 0..s {
            let r = lcg(&mut st);
            v[i * s + j] = if j > i {
                (r as i64 % lim) * if r & 1 == 0 { 1 } else { -1 }
            } else {
                let off = match r % 4 {
                    0 | 1 => (r >> 2) % (1 << (sh.cfg.frac_bits + 1)),
                    2 => (r >> 2) % (1 << (sh.lb + 1)),
                    _ => (r >> 2) % (1u64 << (sh.span - 2)),
                };
                base - off as i64
            };
        }
        // The row max, at 1 or 2 keys.
        let a = (lcg(&mut st) as usize) % (i + 1);
        v[i * s + a] = base;
        if i > 0 && lcg(&mut st) % 2 == 0 {
            v[i * s + (lcg(&mut st) as usize) % (i + 1)] = base;
        }
    }
    v
}

/// Deployed `(s_max, rho)` of a block (src/stark/wide_exp_ext.rs:312-353).
fn pierre_block_witness(sh: &ExpShape, ns: usize, b: &Block, score: &[i64]) -> (Vec<B>, Vec<i64>) {
    let s = 1usize << ns;
    let cfg = wcfg(sh.cfg);
    let mask = crate::wide::pow2::<B>(crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let term = (1i64 << crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let (mut s_max, mut rho) = (Vec::new(), Vec::new());
    for r in 0..1usize << b.nr {
        let i = b.row_lo + r;
        let row: Vec<B> = (0..1usize << b.nc)
            .map(|c| {
                let v = score[i * s + c];
                let x = crate::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), cfg.frac_bits);
                if c > i { x - mask } else { x }
            })
            .collect();
        let (m, d) = crate::wide_exp::score_deltas(&row, &cfg);
        s_max.push(m);
        for (c, &dv) in d.iter().enumerate() {
            let masked = crate::stark::wide_exp_ext::is_masked(Some(b.row_lo), r, c);
            rho.push(dv as i64 - if masked { term } else { 0 });
        }
    }
    (s_max, rho)
}

fn wparams(sh: &ExpShape, b: &Block) -> cwe::WexpParams {
    cwe::WexpParams {
        n_row_vars: b.nr,
        n_col_vars: b.nc,
        mask: crate::resident::attn::sound::block_mask(sh.nd, b.row_lo),
        n_dim_vars: sh.nd,
        cfg: wcfg(sh.cfg),
    }
}

fn base_col(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| B::from(x)).collect()
}

// --- the deployed code as an oracle --------------------------------------

#[test]
fn digit_tables_equal_pierres() {
    for c in configs() {
        let mine = ExpTables::build(c).unwrap();
        let pierre = WideExpTables::<B>::new(wcfg(c));
        let diffs: Vec<(usize, usize, u64, u64)> = (0..mine.digits.len())
            .flat_map(|j| (0..mine.digits[j].len()).map(move |d| (j, d)))
            .filter(|&(j, d)| mine.digits[j][d] != pierre.int_tables[j][d])
            .map(|(j, d)| (j, d, mine.digits[j][d], pierre.int_tables[j][d]))
            .collect();
        if c.out_frac_bits <= 40 {
            assert!(diffs.is_empty(), "digit tables at {c:?}: {diffs:?}");
        } else {
            // At 2^48 the f64 tables round up 10 entries of fraction .48-.4999.
            assert_eq!(diffs.len(), 10, "{c:?}: {diffs:?}");
            assert!(diffs.iter().all(|&(_, _, m, p)| p == m + 1));
            assert_eq!(diffs[0], (0, 116, 281443839920064, 281443839920065));
        }
    }
}

#[test]
fn chain_equals_pierres_exp_fixed_from_delta() {
    let mut st = 0xc4a1;
    for c in configs() {
        let mine = ExpTables::build(c).unwrap();
        let pierre = WideExpTables::<B>::new(wcfg(c));
        let lb = mine.live_bits().unwrap_or(32);
        let mut ds: Vec<u64> = (0..4000).map(|_| lcg(&mut st) % (1u64 << lb)).collect();
        ds.extend((0..1000).map(|_| lcg(&mut st) << (lcg(&mut st) % 12)));
        ds.extend([0, 1, (1u64 << lb) - 1, 1u64 << lb, (1u64 << lb) + 1, u64::MAX]);
        for d in ds {
            assert_eq!(mine.chain(d), pierre.exp_fixed_from_delta(d), "chain({d}) at {c:?}");
        }
    }
}

#[test]
fn tabexp_equals_pierres_tabexp_production() {
    let (sh, tab) = prod();
    let pierre = pierre_prod();
    assert_eq!((tab.lb, sh.hb, sh.span), (25, 19, 43));
    assert_eq!(tab.lb, pierre.live_bits);
    assert_eq!(Some(tab.lb), cwe::live_delta_bits(&wcfg(sh.cfg)));
    assert_eq!(tab.t.len(), 1 << 25);
    assert!(tab.t == pierre.t, "TabExp differs from the deployed table");
    assert_eq!(tab.t[0], 1 << ATTN_OUT_FRAC);
}

#[test]
fn tabexp_equals_pierres_other_configs() {
    for c in configs() {
        let mine = TabExp::build(&ExpTables::build(c).unwrap());
        let lb = cwe::live_delta_bits(&wcfg(c));
        assert_eq!(mine.as_ref().ok().map(|t| t.lb), lb, "LB at {c:?}");
        if let (Ok(m), Some(l)) = (mine, lb) {
            if l <= 22 {
                assert!(m.t == cwe::TabExp::new(wcfg(c)).unwrap().t, "TabExp at {c:?}");
            }
        }
    }
}

#[test]
fn tabexp_is_zero_above_lb_production() {
    let (_, tab) = prod();
    let tables = ExpTables::build(tab.cfg).unwrap();
    let lb = tab.lb;
    for d in (1u64 << lb)..(1u64 << lb) + (1 << 16) {
        assert_eq!(tables.chain(d), 0, "chain({d})");
    }
    let mut st = 0x2e40;
    for _ in 0..20000 {
        let d = (1u64 << lb) + lcg(&mut st) % (u64::MAX - (1u64 << lb));
        assert_eq!(tables.chain(d), 0, "chain({d})");
    }
    // LB is tight: entries above 2^(LB-1) are still live.
    assert!(tab.t[1 << (lb - 1)] != 0);
    assert_eq!(tables.prefix_lens(), vec![256, 256, 256, 2, 1, 1, 1, 1]);
}

#[test]
fn shape_equals_pierres() {
    use crate::stark::layer_ext as le;
    assert_eq!(MASK_LOG2, le::CAUSAL_MASK_MAGNITUDE_LOG2);
    assert_eq!(BLOCK_DEPTH, crate::resident::attn::sound::CAUSAL_BLOCK_DEPTH);
    assert_eq!(MAX_ENTRIES, crate::wide_exp::WIDE_EXP_MAX_TABLE_ENTRIES);
    for nd in 0..=20usize {
        assert_eq!(reachable_log2(nd), le::reachable_scaled_score_log2(nd));
        assert_eq!(mask_dominates(nd), le::causal_mask_dominates(nd));
        if nd % 2 == 1 || !mask_dominates(nd) {
            assert!(ExpCfg::attention(nd).is_err());
            continue;
        }
        let c = ExpCfg::attention(nd).unwrap();
        assert_eq!(wcfg(c), le::attn_exp_cfg(nd), "attention cfg at nd = {nd}");
        let Ok(lb) = ExpTables::build(c).unwrap().live_bits() else {
            assert_eq!(cwe::live_delta_bits(&wcfg(c)), None, "no TabExp at nd = {nd}");
            continue;
        };
        let sh = ExpShape::new(c, nd, lb).unwrap();
        assert_eq!(sh.span, cwe::rho_span_bits(nd, c.frac_bits));
        assert_eq!(Some(sh.hb), cwe::hi_bits(lb, sh.span));
        let p = cwe::WexpParams { n_row_vars: 1, n_col_vars: 1, mask: Some(0), n_dim_vars: nd, cfg: wcfg(c) };
        assert_eq!(sh.off() as i128, p.off());
    }
}

#[test]
fn cover_equals_causal_blocks() {
    for nd in [2usize, 4, 6, 8, 10, 12, 14] {
        for ns in 1..=16usize {
            let pierre = crate::resident::attn::sound::causal_blocks(ns, nd);
            match cover(ns, nd) {
                Ok(v) => {
                    let mine: Vec<_> = v.iter().map(|b| (b.nr, b.nc, b.row_lo)).collect();
                    assert_eq!(mine, pierre, "cover at ns = {ns}, nd = {nd}");
                }
                Err(e) => {
                    assert_eq!(e, ExpRefuse::MaskNotBinding);
                    assert_eq!(pierre, vec![(ns, ns, 0)], "the deployed fallback");
                }
            }
        }
    }
    // S = 4096: n_b = 18, 19, 21, 23; rows start 0, 512, 1024, 2048.
    let v = cover(12, ND).unwrap();
    assert_eq!(v.iter().map(Block::n).collect::<Vec<_>>(), vec![18, 19, 21, 23]);
    assert_eq!(v.iter().map(|b| (b.nr, b.row_lo)).collect::<Vec<_>>(), vec![(9, 0), (9, 512), (10, 1024), (11, 2048)]);
}

#[test]
fn check_cover_refuses_bad_covers() {
    let good = cover(5, ND).unwrap();
    assert!(check_cover(5, &good).is_ok());
    let mut bad = good.clone();
    bad[2].row_lo += 1;
    assert_eq!(check_cover(5, &bad), Err(ExpRefuse::BadCover), "unaligned or gap");
    let mut bad = good.clone();
    bad.pop();
    assert_eq!(check_cover(5, &bad), Err(ExpRefuse::BadCover), "rows not covered");
    let mut bad = good.clone();
    bad[3].nc -= 1;
    assert_eq!(check_cover(5, &bad), Err(ExpRefuse::BadCover), "a causal key left out");
    let bad = vec![Block { nr: 2, nc: 3, row_lo: 4 }, Block { nr: 2, nc: 3, row_lo: 0 }];
    assert_eq!(check_cover(3, &bad), Err(ExpRefuse::BadCover), "order");
    // A row partition whose middle block starts off its own alignment.
    let bad = vec![
        Block { nr: 1, nc: 1, row_lo: 0 },
        Block { nr: 2, nc: 3, row_lo: 2 },
        Block { nr: 1, nc: 3, row_lo: 6 },
    ];
    assert_eq!(check_cover(3, &bad), Err(ExpRefuse::BadCover), "row_lo % 2^nr");
    assert_eq!(cover(0, ND), Err(ExpRefuse::BadShape));
}

#[test]
fn mask_equals_pierres() {
    let (sh, tab) = prod();
    let mut st = 0x3a5c;
    for ns in 1..=7usize {
        let sc = scores(sh, ns, 77 + ns as u64);
        let hw = build_head(sh, tab, ns, &sc).unwrap();
        for w in &hw.blocks {
            let p = wparams(sh, &w.blk);
            assert_eq!(base_col(&w.mm), cwe::block_mask_column(&p), "mask column");
            for _ in 0..4 {
                let pt = rand_pt(&mut st, w.blk.n());
                let pc: Vec<Goldilocks2> = pt.iter().map(|&e| to_c(e)).collect();
                assert_eq!(mle_base(&w.mm, &pt), from_c(&cwe::block_mask_mle(&p, &pc)), "mask MLE");
            }
        }
    }
}

#[test]
fn witness_equals_pierres_build_witness() {
    let (sh, tab) = prod();
    let pierre = pierre_prod();
    let mut seen_neg = false;
    for ns in 1..=7usize {
        for seed in 0..3u64 {
            let sc = scores(sh, ns, 1000 * ns as u64 + seed);
            let hw = build_head(sh, tab, ns, &sc).unwrap();
            for w in &hw.blocks {
                let p = wparams(sh, &w.blk);
                let (s_max, rho) = pierre_block_witness(sh, ns, &w.blk, &sc);
                let smax_b: Vec<i64> = hw.smax[w.blk.row_lo..w.blk.row_lo + (1 << w.blk.nr)].to_vec();
                let mine_s: Vec<B> = smax_b
                    .iter()
                    .map(|&m| crate::wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), sh.cfg.frac_bits))
                    .collect();
                assert_eq!(mine_s, s_max, "row max");
                let pw = cwe::build_witness(&p, pierre, &s_max, &rho).expect("honest");
                assert_eq!(base_col(&w.lo), pw.cols[cwe::C_LO], "lo");
                assert_eq!(base_col(&w.hi), pw.cols[cwe::C_HI], "hi");
                assert_eq!(base_col(&w.att), pw.cols[cwe::C_ATT], "att");
                assert_eq!(base_col(&w.e), pw.cols[cwe::C_E], "e");
                assert_eq!(w.denom, pw.denom, "D_b");
                for (x, &r) in rho.iter().enumerate() {
                    let m = w.mm[x] == 1;
                    seen_neg |= m && r < 0;
                    assert_eq!(w.e[x], pierre.exp_at(r, m), "exp_at");
                    if !m {
                        let wt = WideExpTables::<B>::new(wcfg(sh.cfg));
                        if x % 97 == 0 {
                            assert_eq!(w.e[x], wt.exp_fixed_from_delta(r as u64), "chain");
                        }
                    }
                }
            }
        }
    }
    assert!(seen_neg, "fixture: a masked residual must be negative");
}

// --- the reference on its own --------------------------------------------

#[test]
fn exact_exp_entries() {
    assert_eq!(exp_entry(0, -21, 20), Ok(1 << 20));
    assert_eq!(exp_entry(1, 6, 62), Ok(0), "x = 64");
    assert_eq!(exp_entry(63, 0, 62).map(|v| v > 0), Ok(false), "exp(-63) 2^62 < 1/2");
    assert_eq!(exp_entry(1, 0, 62).unwrap(), 1696544475317221319, "round(e^-1 2^62)");
    assert_eq!(exp_entry(1, -1, 40).unwrap(), 666887512957, "round(e^-1/2 2^40)");
    assert!(exp_entry(1, 0, 63).is_err());
    assert!(ExpCfg { digit_bits: 64, num_digits: 1, frac_bits: 0, out_frac_bits: 20 }.check().is_err());
    assert!(ExpCfg { digit_bits: 8, num_digits: 8, frac_bits: 21, out_frac_bits: 0 }.check().is_err());
    assert!(ExpCfg { digit_bits: 24, num_digits: 4, frac_bits: 21, out_frac_bits: 20 }.check().is_err());
}

#[test]
fn honest_block_passes_and_tampers_are_refused() {
    let (sh, tab) = prod();
    let ns = 4;
    let hw = build_head(sh, tab, ns, &scores(sh, ns, 9)).unwrap();
    for w in &hw.blocks {
        check_block(sh, tab, w).unwrap();
    }
    let w = &hw.blocks[2];
    let cols = 1usize << w.blk.nc;
    let x0 = w.att.iter().position(|&a| a == 1).unwrap();
    let r0 = x0 / cols;
    let other = (r0 * cols..r0 * cols + cols).find(|&x| x != x0 && w.mm[x] == 0 && w.lo[x] + w.hi[x] != 0);
    let masked = (r0 * cols..r0 * cols + cols).find(|&x| w.mm[x] == 1).unwrap();
    let t = |f: &dyn Fn(&mut BlockWitness)| {
        let mut v = w.clone();
        f(&mut v);
        check_block(sh, tab, &v)
    };
    assert_eq!(t(&|v| v.att[x0] = 2), Err(ExpRefuse::AttNotBit));
    if let Some(o) = other {
        assert_eq!(t(&|v| { v.att[x0] = 0; v.att[o] = 1 }), Err(ExpRefuse::AttOnNonzero));
    }
    assert_eq!(t(&|v| v.att[x0] = 0), Err(ExpRefuse::AttRowSum));
    assert_eq!(
        t(&|v| { v.att[x0] = 0; v.att[masked] = 1; v.lo[masked] = 0; v.hi[masked] = 0 }),
        Err(ExpRefuse::AttOnMasked)
    );
    assert_eq!(t(&|v| v.lo[3] = 1 << sh.lb), Err(ExpRefuse::IndexRange));
    assert_eq!(t(&|v| v.hi[3] = 1 << sh.hb), Err(ExpRefuse::IndexRange));
    assert_eq!(t(&|v| v.denom[1] += 1), Err(ExpRefuse::DenomMismatch));
    assert_eq!(t(&|v| v.mm[masked] = 0), Err(ExpRefuse::MaskMismatch));
    // The mask zeroes e at a masked key whatever its index (E5 binds it).
    assert_eq!(t(&|v| { v.lo[masked] = 0; v.hi[masked] = 0 }), Ok(()));
    // A larger lo at an unmasked live key moves the row sum.
    let live = (0..w.lo.len())
        .find(|&x| w.e[x] != 0 && w.att[x] == 0 && tab.t[w.lo[x] as usize + 1] != w.e[x])
        .unwrap();
    assert_eq!(t(&|v| v.lo[live] += 1), Err(ExpRefuse::DenomMismatch));
}

#[test]
fn builder_refusals() {
    let (sh, tab) = prod();
    let ns = 3;
    let mut sc = scores(sh, ns, 4);
    assert!(build_head(sh, tab, ns, &sc[1..]).is_err());
    sc[9] = 1i64 << (sh.span - 1);
    assert_eq!(build_head(sh, tab, ns, &sc), Err(ExpRefuse::ScoreRange));
    let cfg = ExpCfg::attention(ND).unwrap();
    assert_eq!(ExpShape::new(cfg, ND, 44), Err(ExpRefuse::NoHigh));
    assert_eq!(cover(4, 14), Err(ExpRefuse::MaskNotBinding));
}

#[test]
fn score_identity_e5() {
    let (sh, tab) = prod();
    let mut st = 0x5e5;
    for ns in [2usize, 4, 6] {
        let s = 1usize << ns;
        let sc = scores(sh, ns, 31 + ns as u64);
        let hw = build_head(sh, tab, ns, &sc).unwrap();
        let col = smax_column(std::slice::from_ref(&hw));
        for w in &hw.blocks {
            let b = w.blk;
            let smax_b = &hw.smax[b.row_lo..b.row_lo + (1 << b.nr)];
            let got = score_from_index(sh, w, smax_b);
            let want: Vec<i64> = (0..w.lo.len()).map(|x| sc[(b.row_lo + (x >> b.nc)) * s + (x & ((1 << b.nc) - 1))]).collect();
            assert_eq!(got, want, "score = smax - u + OFF mm");
            // The same identity on MLEs at a random point (the E5 claim).
            let rho = rand_pt(&mut st, b.n());
            let lhs = mle_base(&want.iter().map(|&v| to_field(v as i128)).collect::<Vec<_>>(), &rho);
            let sm = mle_base(&smax_block(&col, ns, 0, &b), &rho[b.nc..]);
            let rhs = sm
                .sub(mle_base(&w.lo, &rho))
                .sub(mle_base(&w.hi, &rho).scale(1u64 << sh.lb))
                .add(mle_base(&w.mm, &rho).scale(sh.off() as u64));
            assert_eq!(lhs, rhs);
        }
    }
}

/// The deployed masked `scaled` sub-matrix of a block, as field values.
fn pierre_scaled(sh: &ExpShape, ns: usize, b: &Block, score: &[i64]) -> Vec<u64> {
    let s = 1usize << ns;
    let mask = crate::wide::pow2::<B>(crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    (0..1usize << b.n())
        .map(|x| {
            let (r, c) = (x >> b.nc, x & ((1 << b.nc) - 1));
            let v = score[(b.row_lo + r) * s + c];
            let f = crate::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), sh.cfg.frac_bits);
            bu(if b.masked(r, c) { f - mask } else { f })
        })
        .collect()
}

#[test]
fn e5_scaled_claim_equals_pierres() {
    let (sh, tab) = prod();
    let pierre = pierre_prod();
    let mut st = 0xe5c;
    for ns in [1usize, 3, 5] {
        let sc = scores(sh, ns, 70 + ns as u64);
        let hw = build_head(sh, tab, ns, &sc).unwrap();
        let col = smax_column(std::slice::from_ref(&hw));
        for w in &hw.blocks {
            let b = w.blk;
            let p = wparams(sh, &b);
            let (s_max, _) = pierre_block_witness(sh, ns, &b, &sc);
            let sm = cwe::smax_columns(&p, pierre, &s_max).unwrap();
            let su = |c: &Vec<B>| c.iter().map(|&x| bu(x)).collect::<Vec<u64>>();
            for _ in 0..3 {
                let pt = rand_pt(&mut st, b.n());
                let row = &pt[b.nc..];
                let mine = e5_scaled_value(
                    sh,
                    mle_base(&smax_block(&col, ns, 0, &b), row),
                    mle_base(&w.lo, &pt),
                    mle_base(&w.hi, &pt),
                    mle_base(&w.mm, &pt),
                );
                let sm_at = [to_c(mle_base(&su(&sm[cwe::SM_LO]), row)), to_c(mle_base(&su(&sm[cwe::SM_HI]), row))];
                let out_at = [to_c(mle_base(&w.lo, &pt)), to_c(mle_base(&w.hi, &pt))];
                let pc: Vec<Goldilocks2> = pt.iter().map(|&e| to_c(e)).collect();
                let theirs = cwe::scaled_claim(&p, pierre, &sm_at, &out_at, pc);
                assert_eq!(mine, from_c(&theirs.value), "E5 vs scaled_claim");
                assert_eq!(mine, mle_base(&pierre_scaled(sh, ns, &b, &sc), &pt), "E5 = MLE of scaled");
            }
        }
    }
}

#[test]
fn e1_e3_identities_hold_on_honest_witness() {
    let (sh, tab) = prod();
    let mut st = 0xe3;
    for ns in [1usize, 3, 5] {
        let s = 1usize << ns;
        let hw = build_head(sh, tab, ns, &scores(sh, ns, 50 + ns as u64)).unwrap();
        let mut full = vec![0u64; s * s];
        for w in &hw.blocks {
            for x in 0..w.e.len() {
                let (r, c) = (x >> w.blk.nc, x & ((1 << w.blk.nc) - 1));
                full[c | ((w.blk.row_lo + r) << ns)] = w.e[x];
            }
        }
        let r_e = rand_pt(&mut st, 2 * ns);
        let v = mle_base(&full, &r_e);
        let parts: Vec<E2> = hw.blocks.iter().map(|w| v_block(ns, w, &r_e)).collect();
        assert_eq!(parts.iter().fold(E2::ZERO, |a, &p| a.add(p)), v, "E1: sum_b v_b = v");
        for (w, &vb) in hw.blocks.iter().zip(&parts) {
            let k = E3Coeffs {
                theta: rand_pt(&mut st, w.blk.nr),
                tau: rand_pt(&mut st, w.blk.n()),
                beta_a: rand_e(&mut st),
                beta_d: rand_e(&mut st),
                beta_att: rand_e(&mut st),
                nu: [rand_e(&mut st), rand_e(&mut st), rand_e(&mut st)],
            };
            assert_eq!(e3_lhs(sh, tab, ns, w, &r_e, &k), e3_rhs(vb, w, &k), "E3");
            let mut bad = w.clone();
            bad.denom[0] += 1;
            assert_ne!(e3_lhs(sh, tab, ns, &bad, &r_e, &k), e3_rhs(vb, &bad, &k));
            let mut bad = w.clone();
            let x0 = bad.att.iter().position(|&a| a == 1).unwrap();
            bad.att[x0] = 0;
            assert_ne!(e3_lhs(sh, tab, ns, &bad, &r_e, &k), e3_rhs(vb, &bad, &k), "att row sum");
        }
    }
}

fn ls_blocks<'a>(hw: &'a HeadWitness, pts: &'a [Vec<E2>], betas: &[(E2, E2)]) -> Vec<LsBlock<'a>> {
    hw.blocks
        .iter()
        .zip(pts)
        .zip(betas)
        .map(|((w, rho), &(bl, bh))| LsBlock { w, rho, beta_lo: bl, beta_hi: bh })
        .collect()
}

#[test]
fn pushforward_identities() {
    for (sh, tab) in [prod().clone(), small()] {
        let mut st = 0x9f;
        let ns = 4;
        let hw = build_head(&sh, &tab, ns, &scores(&sh, ns, 3)).unwrap();
        let pts: Vec<Vec<E2>> = hw.blocks.iter().map(|w| rand_pt(&mut st, w.blk.n())).collect();
        let betas: Vec<(E2, E2)> = hw.blocks.iter().map(|_| (rand_e(&mut st), rand_e(&mut st))).collect();
        let bs = ls_blocks(&hw, &pts, &betas);
        let ylo = y_lo(&sh, &bs).unwrap();
        let yhi = y_hi(&sh, &bs).unwrap();
        // X7: <TabExp, Y_lo> = sum_b beta_lo_b A_b; <Z0, Y_hi> = Y_hi[0].
        let rhs_a = bs.iter().fold(E2::ZERO, |a, b| a.add(b.beta_lo.mul(a_claim(&tab, b.w, b.rho))));
        assert_eq!(inner_sparse(&tab.t, &ylo), rhs_a);
        let rhs_z = bs.iter().fold(E2::ZERO, |a, b| a.add(b.beta_hi.mul(bz_claim(b.w, b.rho))));
        assert_eq!(*yhi.get(&0).unwrap_or(&E2::ZERO), rhs_z);
        if sh.lb <= 12 {
            let d = dense(&ylo, sh.lb);
            let t: Vec<E2> = tab.t.iter().map(|&v| E2::base(v)).collect();
            assert_eq!(d.iter().zip(&t).fold(E2::ZERO, |a, (y, t)| a.add(y.mul(*t))), rhs_a);
        }
        // Y_hi's total weight is sum_b beta_hi_b (each eq sums to 1).
        let tot = yhi.values().fold(E2::ZERO, |a, &v| a.add(v));
        assert_eq!(tot, betas.iter().fold(E2::ZERO, |a, &(_, h)| a.add(h)));
        let gamma = rand_e(&mut st);
        let lo_cols: Vec<(&[u64], &[E2], E2)> = bs.iter().map(|b| (&b.w.lo[..], b.rho, b.beta_lo)).collect();
        let hi_cols: Vec<(&[u64], &[E2], E2)> = bs.iter().map(|b| (&b.w.hi[..], b.rho, b.beta_hi)).collect();
        assert_eq!(ls_identity(&lo_cols, &ylo, gamma), Ok(true));
        assert_eq!(ls_identity(&hi_cols, &yhi, gamma), Ok(true));
        // Move one entry of Y_lo by one index: the identity fails.
        let mut moved = ylo.clone();
        let (&j, &v) = moved.iter().next().unwrap();
        moved.remove(&j);
        let nv = moved.get(&(j + 1)).copied().unwrap_or(E2::ZERO).add(v);
        moved.insert(j + 1, nv);
        assert_eq!(ls_identity(&lo_cols, &moved, gamma), Ok(false));
        assert_eq!(ls_identity(&lo_cols, &ylo, E2::base(j)), Err(ExpRefuse::ZeroDenominator));
        // An index outside the table is refused.
        let mut bad = hw.blocks[0].clone();
        bad.lo[0] = 1 << sh.lb;
        let one = [LsBlock { w: &bad, rho: &pts[0], beta_lo: E2::ONE, beta_hi: E2::ONE }];
        assert_eq!(y_lo(&sh, &one).err(), Some(ExpRefuse::IndexRange));
    }
}

#[test]
fn layer_columns_and_bytes() {
    let (sh, tab) = prod();
    let ns = 3;
    let s = 1usize << ns;
    let h0 = build_head(sh, tab, ns, &scores(sh, ns, 11)).unwrap();
    let h1 = build_head(sh, tab, ns, &scores(sh, ns, 12)).unwrap();
    let col = smax_column(&[h0.clone(), h1.clone()]);
    assert_eq!(col.len(), 2 * s);
    for (h, hw) in [&h0, &h1].iter().enumerate() {
        for w in &hw.blocks {
            let sub = smax_block(&col, ns, h, &w.blk);
            let want: Vec<u64> = hw.smax[w.blk.row_lo..w.blk.row_lo + (1 << w.blk.nr)].iter().map(|&m| to_field(m as i128)).collect();
            assert_eq!(sub, want, "smax_b = smax(row_lo + r + S h)");
            let st = block_stack(w);
            let n = w.lo.len();
            assert_eq!(st.len(), 4 * n);
            assert_eq!((&st[..n], &st[n..2 * n], &st[2 * n..3 * n]), (&w.lo[..], &w.hi[..], &w.att[..]));
            assert!(st[3 * n..].iter().all(|&v| v == 0));
        }
    }
    let pl = denom_payload(7, &[h0.clone(), h1]);
    assert_eq!(&pl[..2], &[7, 0]);
    assert_eq!(pl.len(), 2 + 8 * 2 * s);
    assert_eq!(&pl[2..10], &h0.blocks[0].denom[0].to_le_bytes());
    let row9 = sh.pd_row9();
    assert_eq!(&row9[..8], &[25, 0, 0, 0, 19, 0, 0, 0]);
    assert_eq!(&row9[8..], &[8, 0, 0, 0, 8, 0, 0, 0, 21, 0, 0, 0, 20, 0, 0, 0]);
}

// --- KATs -----------------------------------------------------------------

fn line(o: &mut String, k: &str, v: impl std::fmt::Display) {
    writeln!(o, "{k}: {v}").unwrap();
}

/// KAT block for one head at `(sh, tab)`; inputs first, then outputs.
fn kat_head(o: &mut String, name: &str, sh: &ExpShape, tab: &TabExp, ns: usize, seed: u64) {
    let sc = scores(sh, ns, seed);
    let hw = build_head(sh, tab, ns, &sc).unwrap();
    let mut st = seed ^ 0x4b41_5400;
    writeln!(o, "\n## {name}: 1 head, ns = {ns}, layer 0").unwrap();
    line(o, &format!("{name} SCORES"), sc.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
    line(o, &format!("{name} SMAX"), u64s_hex(&smax_column(std::slice::from_ref(&hw))));
    line(o, &format!("{name} EXP_DENOM payload"), hex(&denom_payload(0, std::slice::from_ref(&hw))));
    let pts: Vec<Vec<E2>> = hw.blocks.iter().map(|w| rand_pt(&mut st, w.blk.n())).collect();
    let betas: Vec<(E2, E2)> = hw.blocks.iter().map(|_| (rand_e(&mut st), rand_e(&mut st))).collect();
    for (b, w) in hw.blocks.iter().enumerate() {
        let k = format!("{name} B{b}");
        line(o, &format!("{k} block"), format!("nr = {}, nc = {}, row_lo = {}", w.blk.nr, w.blk.nc, w.blk.row_lo));
        line(o, &format!("{k} RHO"), hex(&pts[b].iter().flat_map(|e| e.bytes()).collect::<Vec<_>>()));
        line(o, &format!("{k} BETA_LO BETA_HI"), format!("{} {}", hex(&betas[b].0.bytes()), hex(&betas[b].1.bytes())));
        line(o, &format!("{k} LO"), u64s_hex(&w.lo));
        line(o, &format!("{k} HI"), u64s_hex(&w.hi));
        line(o, &format!("{k} ATT"), u64s_hex(&w.att));
        line(o, &format!("{k} D"), u64s_hex(&w.denom));
        line(o, &format!("{k} A_CLAIM"), hex(&a_claim(tab, w, &pts[b]).bytes()));
        line(o, &format!("{k} BZ_CLAIM"), hex(&bz_claim(w, &pts[b]).bytes()));
    }
    let bs = ls_blocks(&hw, &pts, &betas);
    let (ylo, yhi) = (y_lo(sh, &bs).unwrap(), y_hi(sh, &bs).unwrap());
    for (nm, y) in [("Y_LO", &ylo), ("Y_HI", &yhi)] {
        line(o, &format!("{name} {nm} nonzero"), y.len());
        let ent: Vec<u8> = y.iter().flat_map(|(&j, e)| j.to_le_bytes().into_iter().chain(e.bytes())).collect();
        line(o, &format!("{name} {nm} sparse (u64 j ++ E)"), hex(&ent));
    }
    line(o, &format!("{name} IP_TABEXP"), hex(&inner_sparse(&tab.t, &ylo).bytes()));
    line(o, &format!("{name} Y_HI[0]"), hex(&yhi.get(&0).copied().unwrap_or(E2::ZERO).bytes()));
}

fn kat_text() -> String {
    let mut o = String::new();
    writeln!(o, "# Wide-exp KATs, spec v1.2.1 sections 1.8, 9.1, 9.2 rows 9-10, 9.4").unwrap();
    writeln!(o, "# Bytes are hex; u64 and u32 are LE; E = c0 ++ c1 (GF(p^2), X^2 = 7).").unwrap();
    writeln!(o, "# Block index x = r 2^nc + c (col bits are variables 0 .. nc-1).").unwrap();
    writeln!(o, "# Sparse Y lists every nonzero entry in ascending j; others are 0.").unwrap();
    writeln!(o, "# RHO is the point rho_b, variable 0 first. Scores are integers at frac.").unwrap();
    let (sh, tab) = prod();
    writeln!(o, "\n## PROD: attention config at d_h = 64 (nd = 6)").unwrap();
    line(&mut o, "PROD CFG (db, nd, frac, out)", format!("{:?}", (sh.cfg.digit_bits, sh.cfg.num_digits, sh.cfg.frac_bits, sh.cfg.out_frac_bits)));
    let tables = ExpTables::build(sh.cfg).unwrap();
    line(&mut o, "PROD DIGIT prefix lens", format!("{:?}", tables.prefix_lens()));
    for (j, t) in tables.digits.iter().enumerate().take(4) {
        let n = tables.prefix_lens()[j];
        line(&mut o, &format!("PROD DIGIT T{j}[0..{n}]"), u64s_hex(&t[..n]));
    }
    line(&mut o, "PROD LB HB SPAN OFF", format!("{} {} {} {}", sh.lb, sh.hb, sh.span, sh.off()));
    line(&mut o, "PROD PD row 9", hex(&sh.pd_row9()));
    line(&mut o, "PROD TABEXP nonzero", tab.t.iter().filter(|&&v| v != 0).count());
    let idx: Vec<usize> = [0usize, 1, 2, 3, 1000, 65535, 65536].into_iter().chain((17..25).map(|k| 1 << k)).chain([(1 << 25) - 1]).collect();
    line(&mut o, "PROD TABEXP samples (i:t)", idx.iter().map(|&i| format!("{i}:{}", tab.t[i])).collect::<Vec<_>>().join(","));
    line(&mut o, "PROD TABEXP digest", hex(&tab.digest()));
    kat_head(&mut o, "PROD3", sh, tab, 3, 0x6b01);
    let (ss, st) = small();
    writeln!(o, "\n## SMALL: test config (nd = 2), dense table").unwrap();
    line(&mut o, "SMALL CFG (db, nd, frac, out)", format!("{:?}", (ss.cfg.digit_bits, ss.cfg.num_digits, ss.cfg.frac_bits, ss.cfg.out_frac_bits)));
    line(&mut o, "SMALL LB HB SPAN OFF", format!("{} {} {} {}", ss.lb, ss.hb, ss.span, ss.off()));
    line(&mut o, "SMALL PD row 9", hex(&ss.pd_row9()));
    line(&mut o, "SMALL TABEXP", u64s_hex(&st.t));
    line(&mut o, "SMALL TABEXP digest", hex(&st.digest()));
    kat_head(&mut o, "SMALL3", &ss, &st, 3, 0x6b02);
    o
}

#[test]
fn kat_file_exp() {
    let k = kat_text();
    if let Ok(path) = std::env::var("D1_KAT_EXP_OUT") {
        std::fs::write(path, &k).unwrap();
    }
    eprintln!("KAT text BLAKE3: {}", blake3::hash(k.as_bytes()).to_hex());
    assert_eq!(blake3::hash(k.as_bytes()).to_hex().as_str(), KAT_EXP_TEXT_HASH);
}

/// Pins the KAT text; a change to any byte above moves it.
const KAT_EXP_TEXT_HASH: &str = "724d94e99ecc8cc5e51e818d716d724328ac6f788edbc0d4c52ab6ea52b10da0";

#[test]
fn small_tabexp_digest_matches_spec_bytes() {
    let (_, st) = small();
    let mut m = vec![0x01u8];
    m.extend_from_slice(&st.lb.to_le_bytes());
    st.t.iter().for_each(|x| m.extend_from_slice(&x.to_le_bytes()));
    assert_eq!(st.digest(), super::fs::derive_key(super::fs::CTX_PUBLIC_TABLE, &m));
    assert_eq!((st.lb, st.t.len(), st.t[0], st.t[255]), (8, 256, 1 << 16, 0));
}

// --- KAT export for the exp agreement run ----------------------------------

fn e_hex(v: &[E2]) -> String {
    hex(&v.iter().flat_map(|e| e.bytes()).collect::<Vec<_>>())
}

fn sparse_hex(y: &Sparse) -> String {
    hex(&y.iter().flat_map(|(&j, e)| j.to_le_bytes().into_iter().chain(e.bytes())).collect::<Vec<_>>())
}

/// One agreement shape: `nh` heads of `S = 2^ns`, layer 0, inputs then outputs.
fn kat_agree_shape(o: &mut String, name: &str, sh: &ExpShape, tab: &TabExp, ns: usize, nh: usize, seed: u64) {
    let s = 1usize << ns;
    writeln!(o, "\n## {name}: ns = {ns} (S = {s}), H = {nh}, nd = {}, layer 0", sh.nd).unwrap();
    let cfg = sh.cfg;
    line(o, &format!("{name} CFG (db, nd, frac, out)"), format!("{:?}", (cfg.digit_bits, cfg.num_digits, cfg.frac_bits, cfg.out_frac_bits)));
    line(o, &format!("{name} LB HB SPAN OFF"), format!("{} {} {} {}", sh.lb, sh.hb, sh.span, sh.off()));
    line(o, &format!("{name} TABEXP digest"), hex(&tab.digest()));
    let scs: Vec<Vec<i64>> = (0..nh).map(|h| scores(sh, ns, seed + h as u64)).collect();
    let hws: Vec<HeadWitness> = scs.iter().map(|sc| build_head(sh, tab, ns, sc).unwrap()).collect();
    let col = smax_column(&hws);
    for (h, sc) in scs.iter().enumerate() {
        line(o, &format!("{name} H{h} SCORES (i 2^ns + j)"), sc.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
    }
    line(o, &format!("{name} SMAX column (row + S h)"), u64s_hex(&col));
    line(o, &format!("{name} EXP_DENOM payload"), hex(&denom_payload(0, &hws)));
    let mut st = seed ^ 0x4147_5245;
    let mut ls_pts = Vec::new();
    let mut ls_betas = Vec::new();
    let (mut partial, mut neg_masked) = (0usize, 0usize);
    for (h, hw) in hws.iter().enumerate() {
        let r_e = rand_pt(&mut st, 2 * ns);
        line(o, &format!("{name} H{h} R_E (col bits, then row bits)"), e_hex(&r_e));
        let mut v_sum = E2::ZERO;
        for (b, w) in hw.blocks.iter().enumerate() {
            let k = format!("{name} H{h} B{b}");
            let blk = w.blk;
            let n_m = w.mm.iter().filter(|&&m| m == 1).count();
            partial += usize::from(n_m > 0 && n_m < w.mm.len());
            let rows = 1usize << blk.nr;
            let cols = 1usize << blk.nc;
            for x in 0..w.mm.len() {
                let (r, c) = (x / cols, x % cols);
                let i = blk.row_lo + r;
                neg_masked += usize::from(w.mm[x] == 1 && scs[h][i * s + c] > hw.smax[i]);
            }
            line(o, &format!("{k} block"), format!("nr = {}, nc = {}, row_lo = {}, masked {n_m} of {}", blk.nr, blk.nc, blk.row_lo, rows * cols));
            let rho = rand_pt(&mut st, blk.n());
            let (bl, bh) = (rand_e(&mut st), rand_e(&mut st));
            line(o, &format!("{k} RHO"), e_hex(&rho));
            line(o, &format!("{k} BETA_LO BETA_HI"), format!("{} {}", hex(&bl.bytes()), hex(&bh.bytes())));
            line(o, &format!("{k} LO"), u64s_hex(&w.lo));
            line(o, &format!("{k} HI"), u64s_hex(&w.hi));
            line(o, &format!("{k} ATT"), u64s_hex(&w.att));
            line(o, &format!("{k} MM"), u64s_hex(&w.mm));
            line(o, &format!("{k} STACK (lo, hi, att, 0)"), u64s_hex(&block_stack(w)));
            line(o, &format!("{k} D_b"), u64s_hex(&w.denom));
            let sum_d = w.denom.iter().fold(0u64, |a, &d| super::add_mod(a, d));
            line(o, &format!("{k} SUM_D_b"), hex(&sum_d.to_le_bytes()));
            line(o, &format!("{k} A_CLAIM"), hex(&a_claim(tab, w, &rho).bytes()));
            line(o, &format!("{k} BZ_CLAIM"), hex(&bz_claim(w, &rho).bytes()));
            let row = &rho[blk.nc..];
            let e5 = e5_scaled_value(
                sh,
                mle_base(&smax_block(&col, ns, h, &blk), row),
                mle_base(&w.lo, &rho),
                mle_base(&w.hi, &rho),
                mle_base(&w.mm, &rho),
            );
            line(o, &format!("{k} E5 at RHO"), hex(&e5.bytes()));
            let vb = v_block(ns, w, &r_e);
            line(o, &format!("{k} V_b at R_E"), hex(&vb.bytes()));
            v_sum = v_sum.add(vb);
            ls_pts.push(rho);
            ls_betas.push((bl, bh));
        }
        line(o, &format!("{name} H{h} V (sum_b V_b)"), hex(&v_sum.bytes()));
    }
    let all: Vec<&BlockWitness> = hws.iter().flat_map(|hw| hw.blocks.iter()).collect();
    let bs: Vec<LsBlock> = all
        .iter()
        .zip(&ls_pts)
        .zip(&ls_betas)
        .map(|((w, rho), &(bl, bh))| LsBlock { w, rho, beta_lo: bl, beta_hi: bh })
        .collect();
    let (ylo, yhi) = (y_lo(sh, &bs).unwrap(), y_hi(sh, &bs).unwrap());
    line(o, &format!("{name} Y_LO nonzero"), ylo.len());
    line(o, &format!("{name} Y_LO sparse (u64 j ++ E)"), sparse_hex(&ylo));
    line(o, &format!("{name} Y_HI nonzero"), yhi.len());
    line(o, &format!("{name} Y_HI sparse (u64 j ++ E)"), sparse_hex(&yhi));
    if sh.lb <= 12 {
        line(o, &format!("{name} Y_LO dense (E x 2^LB)"), e_hex(&dense(&ylo, sh.lb)));
    }
    let ip = inner_sparse(&tab.t, &ylo);
    line(o, &format!("{name} IP_TABEXP <TabExp, Y_lo>"), hex(&ip.bytes()));
    line(o, &format!("{name} Y_HI[0] = <Z0, Y_hi>"), hex(&yhi.get(&0).copied().unwrap_or(E2::ZERO).bytes()));
    let rhs = bs.iter().fold(E2::ZERO, |a, b| a.add(b.beta_lo.mul(a_claim(tab, b.w, b.rho))));
    assert_eq!(ip, rhs, "<TabExp, Y_lo> = sum beta_lo A_b");
    line(o, &format!("{name} partial blocks, masked cells above smax"), format!("{partial}, {neg_masked}"));
    assert_eq!(partial, all.len(), "every staircase block is partial");
}

fn kat_agree_text() -> String {
    let mut o = String::new();
    for l in [
        "# Wide-exp KATs for the D1 = D2 exp agreement run, spec v1.2.2 (e633ddce)",
        "# 1.8, 9.1, 9.2 rows 9-10, 9.4. Generated by tests_exp::kat_file_exp_v122.",
        "# Hex is bytes in order. u64 = 8 B LE, canonical in [0, p). Signed values",
        "# use the centred map (v < 0 -> p + v). E = c0 ++ c1, 16 B, GF(p^2), X^2 = 7.",
        "# Block index x = c + 2^nc r (col bits are variables 0 .. nc-1, then nr row",
        "# bits), lowest bit first. A point is its E coordinates, variable 0 first.",
        "# Inputs: CFG, SCORES (integers at frac, index i 2^ns + j), R_E, RHO,",
        "# BETA_LO BETA_HI (challenges given here, not drawn from a transcript).",
        "# TABEXP digest: 9.2 row 10. SMAX column: u64 per row + S h. EXP_DENOM",
        "# payload: 9.4, u16 layer LE, then D_b[r] u64 per (h, b, r).",
        "# LO, HI, ATT, MM: u64 per block index x. STACK: lo ++ hi ++ att ++ 0 (4 n).",
        "# D_b: u64 per row r; SUM_D_b: sum_r D_b[r] mod p, u64.",
        "# A_CLAIM, BZ_CLAIM: E, A_b~(RHO), Bz_b~(RHO). E5 at RHO: E, the deployed",
        "# scaled form (smax~ - lo~ - 2^LB hi~ + OFF mm~) 2^-f - 2^26 mm~.",
        "# V_b at R_E: E, sum_x W_b(x) e(x), W_b = eq(R_E, col + S row) (E1 part).",
        "# Y sparse: (u64 j ++ E) per nonzero entry, ascending j; Y_LO and Y_HI sum",
        "# over every (h, b) in order h, then b. Y_LO dense: E per j < 2^LB.",
        "# IP_TABEXP and Y_HI[0]: E. A partial block holds causal and masked cells.",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let (ss, st) = small();
    kat_agree_shape(&mut o, "EXPA", &ss, &st, 1, 1, 0x7a01);
    kat_agree_shape(&mut o, "EXPB", &ss, &st, 3, 2, 0x7a02);
    let (sh, tab) = prod();
    kat_agree_shape(&mut o, "EXPC", sh, tab, 4, 1, 0x7a03);
    o
}

#[test]
fn kat_file_exp_v122() {
    let k = kat_agree_text();
    if let Ok(path) = std::env::var("D1_KAT_EXP_V122_OUT") {
        std::fs::write(path, &k).unwrap();
    }
    eprintln!("KAT v122 text BLAKE3: {}", blake3::hash(k.as_bytes()).to_hex());
    assert_eq!(blake3::hash(k.as_bytes()).to_hex().as_str(), KAT_EXP_V122_HASH);
}

/// Pins the agreement KAT text; a change to any byte above moves it.
const KAT_EXP_V122_HASH: &str = "3ec74c15aaf5baa3f5ac959f10c581f03916e32c143208697dcaff9215e9ab2d";
